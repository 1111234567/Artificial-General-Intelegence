"""Zero-spill standalone NVRTC kernels and host runners for Wave B1-B4 (`self-evolving-v4`)."""

from __future__ import annotations

import ctypes
from typing import Any

import torch

from .nvrtc_runtime import (
    V4_CUDA_BLOCK_SUM4_VALS,
    V4_CUDA_BLOCK_SUM_64,
    V4FusedRunnerBase,
    _cptr,
    _get_nvrtc_backend,
    _launch,
    check_nvrtc_available,
    get_cached_nvrtc_functions,
)
from ..v4_core import V4_ACTION_DIM, V4_BLOCK_SIZE, V4_D_CROSS, V4_H_DIM, V4_N_BLOCKS, V4_P_EXT, V4_PORTS

_V4_MODULES: dict[tuple[int, int, int], tuple[ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]] = {}
_V4_B2_MODULES: dict[tuple[int, int, int], tuple[ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]] = {}
_V4_B3_MODULES: dict[tuple[int, int, int], tuple[ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]] = {}
_V4_B4_MODULES: dict[tuple[int, int, int], tuple[ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]] = {}


def _v4_continuous_kernel_source() -> bytes:
    src = (
        r"""
#define H_DIM 64
#define N_BLK 4
#define BLK_SZ 16
#define D_CROSS 8
#define P_DIM 20
#define P_EXT 18
#define A_DIM 4
#define EPS_V4 1e-4f
#define LOGIT_CAP 6.0f
#define V4_GAIN 2.5f
#define V4_LP_BETA 1.55f
#define V4_GAMMA_S1 0.46f

"""
        + V4_CUDA_BLOCK_SUM_64
        + r"""

__device__ __forceinline__ void block_sum4_to_shared(
    float v0, float v1, float v2, float v3,
    float s_red4[A_DIM][2],
    float* s_out4,
    const float* d_ba,
    int add_ba
) {
    unsigned int mask = 0xFFFFFFFFu;
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        v0 += __shfl_xor_sync(mask, v0, off);
        v1 += __shfl_xor_sync(mask, v1, off);
        v2 += __shfl_xor_sync(mask, v2, off);
        v3 += __shfl_xor_sync(mask, v3, off);
    }
    int tid = threadIdx.x;
    int wid = tid >> 5;
    if ((tid & 31) == 0) {
        s_red4[0][wid] = v0;
        s_red4[1][wid] = v1;
        s_red4[2][wid] = v2;
        s_red4[3][wid] = v3;
    }
    __syncthreads();
    if (tid == 0) {
        s_out4[0] = s_red4[0][0] + s_red4[0][1] + (add_ba ? d_ba[0] : 0.0f);
        s_out4[1] = s_red4[1][0] + s_red4[1][1] + (add_ba ? d_ba[1] : 0.0f);
        s_out4[2] = s_red4[2][0] + s_red4[2][1] + (add_ba ? d_ba[2] : 0.0f);
        s_out4[3] = s_red4[3][0] + s_red4[3][1] + (add_ba ? d_ba[3] : 0.0f);
    }
    __syncthreads();
}

"""
        + V4_CUDA_BLOCK_SUM4_VALS
        + r"""

__device__ __forceinline__ float dev_relu_key_64(float dv, float* s_warp, int tid) {
    float m = block_sum_64(dv, s_warp) * (1.0f / 64.0f);
    float a = fmaxf(0.0f, dv - m);
    float n2 = block_sum_64(a * a, s_warp);
    return a * rsqrtf(n2 + EPS_V4);
}

__device__ __forceinline__ void sample_action_4_shared(
    const float* s_slow,
    const float* s_fast,
    const int* s_inv_act,
    float draw_u,
    int* s_out_log_phys,
    float* s_out_probs_phys
) {
    if (threadIdx.x == 0) {
        int i0 = s_inv_act[0], i1 = s_inv_act[1], i2 = s_inv_act[2], i3 = s_inv_act[3];
        float c0 = LOGIT_CAP * tanhf((V4_GAIN * (s_slow[i0] + s_fast[i0])) / LOGIT_CAP);
        float c1 = LOGIT_CAP * tanhf((V4_GAIN * (s_slow[i1] + s_fast[i1])) / LOGIT_CAP);
        float c2 = LOGIT_CAP * tanhf((V4_GAIN * (s_slow[i2] + s_fast[i2])) / LOGIT_CAP);
        float c3 = LOGIT_CAP * tanhf((V4_GAIN * (s_slow[i3] + s_fast[i3])) / LOGIT_CAP);
        float mx = fmaxf(fmaxf(c0, c1), fmaxf(c2, c3));
        float e0 = expf(c0 - mx), e1 = expf(c1 - mx), e2 = expf(c2 - mx), e3 = expf(c3 - mx);
        float inv_e = 1.0f / fmaxf(e0 + e1 + e2 + e3, 1e-8f);
        float p0 = e0 * inv_e, p1 = e1 * inv_e, p2 = e2 * inv_e, p3 = e3 * inv_e;
        int act_log = 0;
        float cdf = p0;
        if (draw_u >= cdf) { act_log = 1; }
        cdf += p1;
        if (draw_u >= cdf) { act_log = 2; }
        cdf += p2;
        if (draw_u >= cdf) { act_log = 3; }
        s_out_log_phys[0] = act_log;
        s_out_log_phys[1] = s_inv_act[act_log];
        s_out_probs_phys[i0] = p0;
        s_out_probs_phys[i1] = p1;
        s_out_probs_phys[i2] = p2;
        s_out_probs_phys[i3] = p3;
    }
    __syncthreads();
}

__device__ __forceinline__ void zero_sum_slow_grad_4_shared(
    float r, int phys_act, const float* s_slow, float* s_m_out
) {
    if (threadIdx.x == 0) {
        float c0 = LOGIT_CAP * tanhf((V4_GAIN * s_slow[0]) / LOGIT_CAP);
        float c1 = LOGIT_CAP * tanhf((V4_GAIN * s_slow[1]) / LOGIT_CAP);
        float c2 = LOGIT_CAP * tanhf((V4_GAIN * s_slow[2]) / LOGIT_CAP);
        float c3 = LOGIT_CAP * tanhf((V4_GAIN * s_slow[3]) / LOGIT_CAP);
        float mx = fmaxf(fmaxf(c0, c1), fmaxf(c2, c3));
        float e0 = expf(c0 - mx), e1 = expf(c1 - mx), e2 = expf(c2 - mx), e3 = expf(c3 - mx);
        float inv_e = 1.0f / fmaxf(e0 + e1 + e2 + e3, 1e-8f);
        s_m_out[0] = e0 * inv_e;
        s_m_out[1] = e1 * inv_e;
        s_m_out[2] = e2 * inv_e;
        s_m_out[3] = e3 * inv_e;
        float p_a = s_m_out[phys_act];
        if (r >= 0.0f) {
            #pragma unroll
            for (int a = 0; a < A_DIM; ++a) {
                s_m_out[a] = 2.0f * r * (((a == phys_act) ? 1.0f : 0.0f) - s_m_out[a]);
            }
        } else {
            float denom = fmaxf(1e-4f, 1.0f - p_a);
            float s_neg = 0.0f;
            #pragma unroll
            for (int a = 0; a < A_DIM; ++a) {
                if (a != phys_act) {
                    float val = -2.0f * r * p_a * (s_m_out[a] / denom);
                    s_m_out[a] = val;
                    s_neg += val;
                }
            }
            s_m_out[phys_act] = -s_neg;
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void zero_sum_reinforce_grad_4_shared(
    float r, int phys_act, const float* s_slow, float* s_m_out
) {
    if (threadIdx.x == 0) {
        float c0 = LOGIT_CAP * tanhf((V4_GAIN * s_slow[0]) / LOGIT_CAP);
        float c1 = LOGIT_CAP * tanhf((V4_GAIN * s_slow[1]) / LOGIT_CAP);
        float c2 = LOGIT_CAP * tanhf((V4_GAIN * s_slow[2]) / LOGIT_CAP);
        float c3 = LOGIT_CAP * tanhf((V4_GAIN * s_slow[3]) / LOGIT_CAP);
        float mx = fmaxf(fmaxf(c0, c1), fmaxf(c2, c3));
        float e0 = expf(c0 - mx), e1 = expf(c1 - mx), e2 = expf(c2 - mx), e3 = expf(c3 - mx);
        float inv_e = 1.0f / fmaxf(e0 + e1 + e2 + e3, 1e-8f);
        float p0 = e0 * inv_e, p1 = e1 * inv_e, p2 = e2 * inv_e, p3 = e3 * inv_e;
        s_m_out[0] = 2.0f * r * (((phys_act == 0) ? 1.0f : 0.0f) - p0);
        s_m_out[1] = 2.0f * r * (((phys_act == 1) ? 1.0f : 0.0f) - p1);
        s_m_out[2] = 2.0f * r * (((phys_act == 2) ? 1.0f : 0.0f) - p2);
        s_m_out[3] = 2.0f * r * (((phys_act == 3) ? 1.0f : 0.0f) - p3);
    }
    __syncthreads();
}

__device__ __forceinline__ float slow_prob_chosen_4_shared(
    const float* s_slow, int phys_act, float* s_tmp_scalar
) {
    if (threadIdx.x == 0) {
        float c0 = LOGIT_CAP * tanhf((V4_GAIN * s_slow[0]) / LOGIT_CAP);
        float c1 = LOGIT_CAP * tanhf((V4_GAIN * s_slow[1]) / LOGIT_CAP);
        float c2 = LOGIT_CAP * tanhf((V4_GAIN * s_slow[2]) / LOGIT_CAP);
        float c3 = LOGIT_CAP * tanhf((V4_GAIN * s_slow[3]) / LOGIT_CAP);
        float mx = fmaxf(fmaxf(c0, c1), fmaxf(c2, c3));
        float e0 = expf(c0 - mx), e1 = expf(c1 - mx), e2 = expf(c2 - mx), e3 = expf(c3 - mx);
        float inv_e = 1.0f / fmaxf(e0 + e1 + e2 + e3, 1e-8f);
        float p_ch = (phys_act == 0) ? (e0 * inv_e)
                   : ((phys_act == 1) ? (e1 * inv_e)
                   : ((phys_act == 2) ? (e2 * inv_e) : (e3 * inv_e)));
        s_tmp_scalar[0] = p_ch;
    }
    __syncthreads();
    float res = s_tmp_scalar[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ void zero_sum_fast_target_4_shared(
    float r, int phys_act, const float* s_probs_phys, float* s_tgt_out
) {
    if (threadIdx.x == 0) {
        float other_sum = 0.0f;
        #pragma unroll
        for (int a = 0; a < A_DIM; ++a) {
            if (a != phys_act) other_sum += s_probs_phys[a];
        }
        if (other_sum > 1e-6f) {
            float inv_os = 1.0f / other_sum;
            #pragma unroll
            for (int a = 0; a < A_DIM; ++a) {
                s_tgt_out[a] = r * ((a == phys_act) ? 1.0f : (-s_probs_phys[a] * inv_os));
            }
        } else {
            #pragma unroll
            for (int a = 0; a < A_DIM; ++a) {
                s_tgt_out[a] = (a == phys_act) ? r : 0.0f;
            }
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void acc_covh_tick(
    float h_val, float* s_h, float* out_covh, int tid
) {
    s_h[tid] = h_val;
    __syncthreads();
    for (int j = 0; j < H_DIM; ++j) {
        out_covh[tid * (H_DIM + 1) + j] += h_val * s_h[j];
    }
    out_covh[tid * (H_DIM + 1) + H_DIM] += h_val;
    if (tid == 0) {
        for (int j = 0; j < H_DIM; ++j) {
            out_covh[H_DIM * (H_DIM + 1) + j] += s_h[j];
        }
        out_covh[H_DIM * (H_DIM + 1) + H_DIM] += 1.0f;
    }
    __syncthreads();
}

__device__ __forceinline__ float rec_step_from_shared(
    int tid, int mb,
    const float* s_h,
    const float* wloc,
    const float* wcross,
    const int* ic,
    float bh_plus_ux_plus_vn,
    float tau_i,
    float om_tau_i,
    float h_prev
) {
    float acc = bh_plus_ux_plus_vn;
    int base_b = mb * BLK_SZ;
    #pragma unroll
    for (int j = 0; j < BLK_SZ; ++j) acc += wloc[j] * s_h[base_b + j];
    #pragma unroll
    for (int k = 0; k < D_CROSS; ++k) acc += wcross[k] * s_h[ic[k]];
    float res = om_tau_i * h_prev + tau_i * tanhf(acc);
    __syncthreads();
    return res;
}

extern "C" __global__ void fused_v4_continuous_train_block(
    const float* __restrict__ d_Wloc,
    const float* __restrict__ d_Wcross,
    const long long* __restrict__ d_idxcross,
    const float* __restrict__ d_Uh,
    const float* __restrict__ d_bh,
    const float* __restrict__ d_Wah,
    const float* __restrict__ d_ba,
    const float* __restrict__ d_tau,
    float* __restrict__ d_h,
    float* __restrict__ d_hema,
    float* __restrict__ d_F,
    float* __restrict__ d_Wpred,
    float* __restrict__ d_meanx,
    float* __restrict__ d_meany,
    float* __restrict__ d_mseslow,
    float* __restrict__ d_msefast,
    float* __restrict__ d_cnta,
    float* __restrict__ d_scalars,
    const float* __restrict__ d_x1ext,
    const float* __restrict__ d_x2cond,
    const float* __restrict__ d_r1cond,
    const long long* __restrict__ d_tgt2cond,
    const int* __restrict__ d_gaps,
    const float* __restrict__ d_draws1,
    const float* __restrict__ d_draws2,
    const float* __restrict__ d_shufr1,
    const float* __restrict__ d_shufr2,
    const float* __restrict__ d_xi1,
    const float* __restrict__ d_xi2,
    const int* __restrict__ d_pp,
    const int* __restrict__ d_ap,
    float* __restrict__ out_gwloc,
    float* __restrict__ out_gwcross,
    float* __restrict__ out_guh,
    float* __restrict__ out_gbh,
    float* __restrict__ out_gwah,
    float* __restrict__ out_gba,
    float* __restrict__ out_covx,
    float* __restrict__ out_covh,
    float* __restrict__ out_stats,
    int v_n,
    int s1_ticks,
    int delay_ticks,
    int s2_ticks,
    float sigma_eff,
    int curiosity_code,
    int use_meta_plasticity,
    float fixed_alpha_f,
    float fixed_eta_f,
    int use_slow,
    int use_fast
) {
    int tid = threadIdx.x;
    int mb = tid >> 4;
    int ul = tid & 15;

    __shared__ float s_h[H_DIM];
    __shared__ float s_hsum1[H_DIM];
    __shared__ float s_hsum2[H_DIM];
    __shared__ float s_warp[2];
    __shared__ float s_red4[A_DIM][2];
    __shared__ float s_x1[P_DIM];
    __shared__ float s_x2[P_DIM];
    __shared__ float s_dx[P_DIM];
    __shared__ int s_pp[P_DIM];
    __shared__ int s_inv_act[A_DIM];
    __shared__ float s_slow1[A_DIM];
    __shared__ float s_slow2[A_DIM];
    __shared__ float s_fast[A_DIM];
    __shared__ float s_p1[A_DIM];
    __shared__ float s_p2[A_DIM];
    __shared__ float s_m1[A_DIM];
    __shared__ float s_m2[A_DIM];
    __shared__ float s_eff[A_DIM];
    __shared__ float s_f2s[A_DIM];
    __shared__ int s_act1[2];
    __shared__ int s_act2[2];
    __shared__ float s_sc[4];

    if (tid < P_DIM) {
        s_pp[tid] = (d_pp != nullptr) ? d_pp[tid] : tid;
        for (int j = 0; j < P_DIM; ++j) out_covx[tid * P_DIM + j] = 0.0f;
    }
    if (tid < A_DIM) {
        int a_mapped = (d_ap != nullptr) ? d_ap[tid] : tid;
        s_inv_act[a_mapped] = tid;
        out_gba[tid] = 0.0f;
    }
    for (int j = 0; j < BLK_SZ; ++j) out_gwloc[tid * BLK_SZ + j] = 0.0f;
    for (int k = 0; k < D_CROSS; ++k) out_gwcross[tid * D_CROSS + k] = 0.0f;
    for (int p = 0; p < P_DIM; ++p) out_guh[tid * P_DIM + p] = 0.0f;
    out_gbh[tid] = 0.0f;
    for (int a = 0; a < A_DIM; ++a) out_gwah[a * H_DIM + tid] = 0.0f;
    for (int j = 0; j <= H_DIM; ++j) out_covh[tid * (H_DIM + 1) + j] = 0.0f;
    if (tid == 0) {
        for (int j = 0; j <= H_DIM; ++j) out_covh[H_DIM * (H_DIM + 1) + j] = 0.0f;
    }
    __syncthreads();

    float wloc[BLK_SZ];
    #pragma unroll
    for (int j = 0; j < BLK_SZ; ++j) {
        wloc[j] = d_Wloc[(mb * BLK_SZ + ul) * BLK_SZ + j];
    }
    float wcross[D_CROSS];
    int ic[D_CROSS];
    #pragma unroll
    for (int k = 0; k < D_CROSS; ++k) {
        wcross[k] = d_Wcross[tid * D_CROSS + k];
        ic[k] = (int)d_idxcross[tid * D_CROSS + k];
    }
    float fc0 = d_F[0 * H_DIM + tid];
    float fc1 = d_F[1 * H_DIM + tid];
    float fc2 = d_F[2 * H_DIM + tid];
    float fc3 = d_F[3 * H_DIM + tid];

    float bh_i = d_bh[tid];
    float tau_i = d_tau[tid];
    float om_tau_i = 1.0f - tau_i;
    float h = d_h[tid];
    float h_ema = d_hema[tid];

    float r1_base = d_scalars[0];
    float r2_base = d_scalars[1];
    float slow2_r_base = d_scalars[2];
    float r2_ext_ema = d_scalars[3];
    float slow2_r_ema = d_scalars[4];
    float shock_ema = d_scalars[5];
    float r1_cnt = d_scalars[6];

    float ep_hits2 = 0.0f;
    float ep_slow2_r = 0.0f;
    float ep_probe = 0.0f;
    float lp_peak = 0.0f;
    float lp_boring_last = 0.0f;
    float lp_probe_last = 0.0f;

    for (int v = 0; v < v_n; ++v) {
        int gt = d_gaps[v];
        for (int tk = 0; tk < gt; ++tk) {
            acc_covh_tick(h, s_h, out_covh, tid);
            h = rec_step_from_shared(tid, mb, s_h, wloc, wcross, ic, bh_i, tau_i, om_tau_i, h);
        }

        if (tid < P_DIM) {
            int src_p = s_pp[tid];
            s_x1[tid] = (src_p < P_EXT) ? d_x1ext[v * P_EXT + src_p] : 0.0f;
        }
        __syncthreads();
        if (tid < P_DIM) {
            float xi_val = (float)s1_ticks * s_x1[tid];
            for (int j = 0; j < P_DIM; ++j) out_covx[tid * P_DIM + j] += xi_val * s_x1[j];
        }
        float ux1 = 0.0f;
        for (int p = 0; p < P_DIM; ++p) ux1 += d_Uh[tid * P_DIM + p] * s_x1[p];

        float vn1 = (use_slow && sigma_eff > 1e-4f && d_xi1 != nullptr) ? d_xi1[v * H_DIM + tid] : 0.0f;
        float vn2 = (use_slow && sigma_eff > 1e-4f && d_xi2 != nullptr) ? d_xi2[v * H_DIM + tid] : 0.0f;

        float h_sum1 = 0.0f;
        for (int tk = 0; tk < s1_ticks; ++tk) {
            float hp = h;
            h_sum1 += hp;
            acc_covh_tick(hp, s_h, out_covh, tid);
            h = rec_step_from_shared(tid, mb, s_h, wloc, wcross, ic, bh_i + ux1 + vn1, tau_i, om_tau_i, hp);
        }
        float h_dec1 = h;
        acc_covh_tick(h_dec1, s_h, out_covh, tid);

        block_sum4_to_shared(
            d_Wah[0 * H_DIM + tid] * h_dec1,
            d_Wah[1 * H_DIM + tid] * h_dec1,
            d_Wah[2 * H_DIM + tid] * h_dec1,
            d_Wah[3 * H_DIM + tid] * h_dec1,
            s_red4, s_slow1, d_ba, 1
        );
        if (tid == 0) {
            s_fast[0] = s_fast[1] = s_fast[2] = s_fast[3] = 0.0f;
        }
        __syncthreads();

        sample_action_4_shared(s_slow1, s_fast, s_inv_act, d_draws1[v], s_act1, s_p1);
        int a1_log = s_act1[0];
        int a1_phys = s_act1[1];
        if (a1_log == 2) ep_probe += 1.0f;

        for (int tk = 0; tk < delay_ticks; ++tk) {
            float hp = h;
            h_sum1 += hp;
            acc_covh_tick(hp, s_h, out_covh, tid);
            h = rec_step_from_shared(tid, mb, s_h, wloc, wcross, ic, bh_i + vn1, tau_i, om_tau_i, hp);
        }
        s_hsum1[tid] = h_sum1;

        if (tid < P_DIM) {
            int src_p = s_pp[tid];
            s_x2[tid] = (src_p < P_EXT) ? d_x2cond[(v * A_DIM + a1_log) * P_EXT + src_p] : 0.0f;
        }
        __syncthreads();
        if (tid < P_DIM) {
            float x2_val = (float)s2_ticks * s_x2[tid];
            for (int j = 0; j < P_DIM; ++j) out_covx[tid * P_DIM + j] += x2_val * s_x2[j];
        }

        float mx_t = 0.0f, my_t = 0.0f, dy_t = 0.0f, raw_sq_t = 0.0f;
        if (tid < P_DIM) {
            int off1 = a1_phys * P_DIM + tid;
            mx_t = d_meanx[off1];
            my_t = d_meany[off1];
            dy_t = s_x2[tid] - my_t;
            raw_sq_t = s_x2[tid] * s_x2[tid];
        }
        __syncthreads();
        float err_t = 0.0f, err_sq_t = 0.0f, ty_sq_t = 0.0f, dx_sq_t = 0.0f;
        if (tid < P_DIM) {
            float pred_t = 0.0f;
            int base_w = a1_phys * P_DIM * P_DIM + tid * P_DIM;
            for (int j = 0; j < P_DIM; ++j) pred_t += d_Wpred[base_w + j] * s_x1[j];
            err_t = s_x2[tid] - pred_t;
            err_sq_t = err_t * err_t;
            ty_sq_t = dy_t * dy_t;
            dx_sq_t = s_x1[tid] * s_x1[tid];
        }
        block_sum4_vals(ty_sq_t, err_sq_t, dx_sq_t, raw_sq_t, s_red4, s_sc);
        float c_now = d_cnta[a1_phys];
        if (tid == 0) {
            float ty_sq = s_sc[0], err_sq = s_sc[1], raw_sq = s_sc[3];
            float bonus_lp = 0.0f;
            if (c_now >= 1.0f) {
                float ms = 0.85f * d_mseslow[a1_phys] + 0.15f * err_sq;
                float mf = 0.55f * d_msefast[a1_phys] + 0.45f * err_sq;
                d_mseslow[a1_phys] = ms;
                d_msefast[a1_phys] = mf;
                if (curiosity_code == 1) {
                    bonus_lp = fminf(1.0f, fmaxf(0.0f, (ms - mf) / (ms + 0.5f) - 0.08f));
                } else if (curiosity_code == 2) {
                    bonus_lp = fminf(1.0f, fmaxf(0.0f, (ty_sq - err_sq) / 7.8f));
                } else if (curiosity_code == 3) {
                    bonus_lp = fminf(1.0f, fmaxf(0.0f, err_sq / 6.0f));
                }
            } else {
                d_mseslow[a1_phys] = raw_sq;
                d_msefast[a1_phys] = raw_sq;
            }
            d_cnta[a1_phys] = c_now + 1.0f;
            s_sc[0] = bonus_lp;
        }
        __syncthreads();
        if (tid < P_DIM) {
            float dx_sq = s_sc[2];
            float alpha_p = 0.55f / (dx_sq + 0.5f);
            int base_w = a1_phys * P_DIM * P_DIM + tid * P_DIM;
            for (int j = 0; j < P_DIM; ++j) {
                d_Wpred[base_w + j] = 0.99f * d_Wpred[base_w + j] + alpha_p * err_t * s_x1[j];
            }
            float inv_c = 1.0f / (c_now + 1.0f);
            int off1 = a1_phys * P_DIM + tid;
            d_meanx[off1] = mx_t + (s_x1[tid] - mx_t) * inv_c;
            d_meany[off1] = my_t + (s_x2[tid] - my_t) * inv_c;
        }
        __syncthreads();
        float bonus_lp = s_sc[0];
        if (bonus_lp > lp_peak) lp_peak = bonus_lp;
        if (a1_log == 0) lp_boring_last = bonus_lp;
        else if (a1_log == 2) lp_probe_last = bonus_lp;

        float ux2 = 0.0f;
        for (int p = 0; p < P_DIM; ++p) ux2 += d_Uh[tid * P_DIM + p] * s_x2[p];

        float h_sum2 = 0.0f;
        for (int tk = 0; tk < s2_ticks; ++tk) {
            float hp = h;
            h_sum2 += hp;
            acc_covh_tick(hp, s_h, out_covh, tid);
            h = rec_step_from_shared(tid, mb, s_h, wloc, wcross, ic, bh_i + ux2 + vn2, tau_i, om_tau_i, hp);
        }
        float h_dec2 = h;
        acc_covh_tick(h_dec2, s_h, out_covh, tid);
        s_hsum2[tid] = h_sum2;
        __syncthreads();

        h_ema = (r1_cnt < 0.5f) ? h_dec2 : (0.82f * h_ema + 0.18f * h_dec2);
        float kn2 = dev_relu_key_64(h_dec2 - h_ema, s_warp, tid);

        block_sum4_to_shared(
            d_Wah[0 * H_DIM + tid] * h_dec2,
            d_Wah[1 * H_DIM + tid] * h_dec2,
            d_Wah[2 * H_DIM + tid] * h_dec2,
            d_Wah[3 * H_DIM + tid] * h_dec2,
            s_red4, s_slow2, d_ba, 1
        );
        if (use_fast) {
            block_sum4_vals(fc0 * kn2, fc1 * kn2, fc2 * kn2, fc3 * kn2, s_red4, s_fast);
        } else if (tid == 0) {
            s_fast[0] = s_fast[1] = s_fast[2] = s_fast[3] = 0.0f;
        }
        __syncthreads();

        sample_action_4_shared(s_slow2, s_fast, s_inv_act, d_draws2[v], s_act2, s_p2);
        int a2_log = s_act2[0];
        int a2_phys = s_act2[1];

        float hit2 = (a2_log == (int)d_tgt2cond[v * A_DIM + a1_log]) ? 1.0f : 0.0f;
        ep_hits2 += hit2;
        float r2_ext = (d_shufr2 != nullptr) ? d_shufr2[v] : (2.0f * hit2 - 1.0f);
        float r1_ext = (d_shufr1 != nullptr) ? d_shufr1[v] : d_r1cond[v * A_DIM + a1_log];

        int slow2_act = 0;
        float best_s2 = s_slow2[s_inv_act[0]];
        #pragma unroll
        for (int a = 1; a < A_DIM; ++a) {
            float val = s_slow2[s_inv_act[a]];
            if (val > best_s2) { best_s2 = val; slow2_act = a; }
        }
        float r2_slow = (slow2_act == a2_log) ? r2_ext : -r2_ext;
        ep_slow2_r += r2_slow;

        float r1_tot = r1_ext + V4_GAMMA_S1 * r2_ext + ((curiosity_code != 0) ? (V4_LP_BETA * bonus_lp) : 0.0f);
        if (r1_cnt < 0.5f) {
            r1_base = r1_tot;
        }
        float adv1 = r1_tot - r1_base;
        r1_base = 0.90f * r1_base + 0.10f * r1_tot;

        float adv2_tot = r2_ext - r2_base;
        float adv2_slow = r2_slow - slow2_r_base;
        r2_base = 0.94f * r2_base + 0.06f * r2_ext;
        slow2_r_base = 0.94f * slow2_r_base + 0.06f * r2_slow;
        r2_ext_ema = 0.96f * r2_ext_ema + 0.04f * r2_ext;
        slow2_r_ema = 0.975f * slow2_r_ema + 0.025f * r2_slow;

        float p_slow_ch = slow_prob_chosen_4_shared(s_slow2, a2_phys, s_sc);
        float u_v = fminf(1.40f, fmaxf(0.0f, 0.85f - r2_ext * (2.0f * p_slow_ch - 1.0f)));
        shock_ema = (r1_cnt < 0.5f) ? u_v : (0.85f * shock_ema + 0.15f * u_v);
        if (r1_cnt < 0.5f) r1_cnt = 1.0f;

        float alpha_f_eff = use_meta_plasticity ? fmaxf(0.78f, fminf(0.85f, 0.85f - 0.05f * shock_ema)) : fixed_alpha_f;
        float eta_f_eff = use_meta_plasticity ? fmaxf(0.30f, fminf(3.20f, 0.30f + 4.8f * fmaxf(0.0f, shock_ema - 0.28f))) : fixed_eta_f;

        if (tid == 0) s_f2s[0] = s_f2s[1] = s_f2s[2] = s_f2s[3] = 0.0f;
        __syncthreads();

        if (use_slow) {
            if (sigma_eff > 1e-4f) {
                float inv_sig = 1.0f / (2.5f * sigma_eff * sigma_eff);
                float c1v = vn1 * ((0.5f * adv2_tot + 0.5f * adv2_slow) * inv_sig);
                float c2v = vn2 * ((0.5f * adv2_tot + 0.5f * adv2_slow) * inv_sig);
                int base_b = mb * BLK_SZ;
                for (int j = 0; j < BLK_SZ; ++j) {
                    out_gwloc[tid * BLK_SZ + j] += c1v * s_hsum1[base_b + j] + c2v * s_hsum2[base_b + j];
                }
                for (int k = 0; k < D_CROSS; ++k) {
                    out_gwcross[tid * D_CROSS + k] += c1v * s_hsum1[ic[k]] + c2v * s_hsum2[ic[k]];
                }
                for (int p = 0; p < P_DIM; ++p) {
                    out_guh[tid * P_DIM + p] += c1v * ((float)s1_ticks * s_x1[p]) + c2v * ((float)s2_ticks * s_x2[p]);
                }
                out_gbh[tid] += c1v * (float)(s1_ticks + delay_ticks) + c2v * (float)s2_ticks;
            }
            zero_sum_reinforce_grad_4_shared(adv1, a1_phys, s_slow1, s_m1);
            zero_sum_slow_grad_4_shared(r2_ext, a2_phys, s_slow2, s_m2);
        }

        if (use_fast) {
            block_sum4_vals(fc0 * kn2, fc1 * kn2, fc2 * kn2, fc3 * kn2, s_red4, s_fast);
            zero_sum_fast_target_4_shared(r2_ext, a2_phys, s_p2, s_eff);
            fc0 = fc0 * alpha_f_eff + 0.85f * (eta_f_eff * s_eff[0] - s_fast[0]) * kn2;
            fc1 = fc1 * alpha_f_eff + 0.85f * (eta_f_eff * s_eff[1] - s_fast[1]) * kn2;
            fc2 = fc2 * alpha_f_eff + 0.85f * (eta_f_eff * s_eff[2] - s_fast[2]) * kn2;
            fc3 = fc3 * alpha_f_eff + 0.85f * (eta_f_eff * s_eff[3] - s_fast[3]) * kn2;

            if (use_slow && r2_ext > 0.0f && r2_ext_ema > 0.50f && slow2_r_ema > 0.15f) {
                block_sum4_vals(fc0 * kn2, fc1 * kn2, fc2 * kn2, fc3 * kn2, s_red4, s_fast);
                if (tid == 0) {
                    #pragma unroll
                    for (int a = 0; a < A_DIM; ++a) {
                        float fv = s_fast[a];
                        float sgn = (fv > 0.0f) ? 1.0f : ((fv < 0.0f) ? -1.0f : 0.0f);
                        float room = fmaxf(0.0f, fminf(2.5f, 2.2f - sgn * s_slow2[a])) / 2.5f;
                        s_f2s[a] = fmaxf(-2.0f, fminf(2.0f, fv)) * room;
                    }
                }
                __syncthreads();
            }
        }

        if (use_slow) {
            out_gwah[0 * H_DIM + tid] += s_m1[0] * h_dec1 + s_m2[0] * h_dec2 + 0.75f * s_f2s[0] * h_dec2;
            out_gwah[1 * H_DIM + tid] += s_m1[1] * h_dec1 + s_m2[1] * h_dec2 + 0.75f * s_f2s[1] * h_dec2;
            out_gwah[2 * H_DIM + tid] += s_m1[2] * h_dec1 + s_m2[2] * h_dec2 + 0.75f * s_f2s[2] * h_dec2;
            out_gwah[3 * H_DIM + tid] += s_m1[3] * h_dec1 + s_m2[3] * h_dec2 + 0.75f * s_f2s[3] * h_dec2;
            if (tid == 0) {
                out_gba[0] += s_m1[0] + s_m2[0] + 0.75f * s_f2s[0];
                out_gba[1] += s_m1[1] + s_m2[1] + 0.75f * s_f2s[1];
                out_gba[2] += s_m1[2] + s_m2[2] + 0.75f * s_f2s[2];
                out_gba[3] += s_m1[3] + s_m2[3] + 0.75f * s_f2s[3];
            }
        }
        __syncthreads();
    }

    if (use_fast) {
        fc0 *= 0.85f; fc1 *= 0.85f; fc2 *= 0.85f; fc3 *= 0.85f;
    }

    float inv_v = 1.0f / (float)v_n;
    for (int j = 0; j < BLK_SZ; ++j) out_gwloc[tid * BLK_SZ + j] *= inv_v;
    for (int k = 0; k < D_CROSS; ++k) out_gwcross[tid * D_CROSS + k] *= inv_v;
    for (int p = 0; p < P_DIM; ++p) out_guh[tid * P_DIM + p] *= inv_v;
    out_gbh[tid] *= inv_v;
    out_gwah[0 * H_DIM + tid] *= inv_v;
    out_gwah[1 * H_DIM + tid] *= inv_v;
    out_gwah[2 * H_DIM + tid] *= inv_v;
    out_gwah[3 * H_DIM + tid] *= inv_v;
    d_F[0 * H_DIM + tid] = fc0;
    d_F[1 * H_DIM + tid] = fc1;
    d_F[2 * H_DIM + tid] = fc2;
    d_F[3 * H_DIM + tid] = fc3;
    d_h[tid] = h;
    d_hema[tid] = h_ema;

    if (tid == 0) {
        out_gba[0] *= inv_v; out_gba[1] *= inv_v; out_gba[2] *= inv_v; out_gba[3] *= inv_v;
        d_scalars[0] = r1_base;
        d_scalars[1] = r2_base;
        d_scalars[2] = slow2_r_base;
        d_scalars[3] = r2_ext_ema;
        d_scalars[4] = slow2_r_ema;
        d_scalars[5] = shock_ema;
        d_scalars[6] = r1_cnt;
        out_stats[0] = ep_hits2;
        out_stats[1] = ep_slow2_r;
        out_stats[2] = ep_probe;
        out_stats[3] = lp_peak;
        out_stats[4] = lp_boring_last;
        out_stats[5] = lp_probe_last;
    }
}

extern "C" __global__ void fused_v4_continuous_eval_batch(
    const float* __restrict__ d_Wloc,
    const float* __restrict__ d_Wcross,
    const long long* __restrict__ d_idxcross,
    const float* __restrict__ d_Uh,
    const float* __restrict__ d_bh,
    const float* __restrict__ d_Wah,
    const float* __restrict__ d_ba,
    const float* __restrict__ d_tau,
    const int* __restrict__ d_pp,
    const int* __restrict__ d_ap,
    const float* __restrict__ d_x1ext,
    const float* __restrict__ d_x2cond,
    const long long* __restrict__ d_tgt2cond,
    const int* __restrict__ d_isopp,
    const int* __restrict__ d_gaps,
    const float* __restrict__ d_draws1,
    const float* __restrict__ d_draws2,
    float* __restrict__ out_acc,
    float* __restrict__ out_opp_hits,
    float* __restrict__ out_opp_cnt,
    float* __restrict__ out_probe_cnt,
    float* __restrict__ out_kn0,
    int lives,
    int visits,
    int s1_ticks,
    int delay_ticks,
    int s2_ticks,
    int use_meta_plasticity,
    float fixed_alpha_f,
    float fixed_eta_f,
    int fast_active,
    int ablate_code
) {
    int life = blockIdx.x;
    if (life >= lives) return;
    int tid = threadIdx.x;
    int mb = tid >> 4;
    int ul = tid & 15;

    __shared__ float s_h[H_DIM];
    __shared__ float s_warp[2];
    __shared__ float s_red4[A_DIM][2];
    __shared__ float s_x[P_DIM];
    __shared__ int s_pp[P_DIM];
    __shared__ int s_inv_act[A_DIM];
    __shared__ float s_slow[A_DIM];
    __shared__ float s_fast[A_DIM];
    __shared__ float s_fast1[A_DIM];
    __shared__ float s_p1[A_DIM];
    __shared__ float s_p2[A_DIM];
    __shared__ float s_eff[A_DIM];
    __shared__ int s_act1[2];
    __shared__ int s_act2[2];

    if (tid < P_DIM) s_pp[tid] = (d_pp != nullptr) ? d_pp[tid] : tid;
    if (tid < A_DIM) {
        int am = (d_ap != nullptr) ? d_ap[tid] : tid;
        s_inv_act[am] = tid;
    }
    __syncthreads();

    float wloc[BLK_SZ];
    #pragma unroll
    for (int j = 0; j < BLK_SZ; ++j) {
        wloc[j] = d_Wloc[(mb * BLK_SZ + ul) * BLK_SZ + j];
    }
    float wcross[D_CROSS];
    int ic[D_CROSS];
    #pragma unroll
    for (int k = 0; k < D_CROSS; ++k) {
        wcross[k] = d_Wcross[tid * D_CROSS + k];
        ic[k] = (int)d_idxcross[tid * D_CROSS + k];
    }
    float fc0 = 0.0f, fc1 = 0.0f, fc2 = 0.0f, fc3 = 0.0f;

    float bh_i = d_bh[tid];
    float tau_i = d_tau[tid];
    float om_tau_i = 1.0f - tau_i;
    float h = 0.0f;
    float h_ema = 0.0f;
    float shock_ema = 0.0f;

    float acc_sum = 0.0f;
    float opp_hits = 0.0f;
    float opp_cnt = 0.0f;
    float probe_cnt = 0.0f;

    for (int v = 0; v < visits; ++v) {
        int lv = life * visits + v;
        int gt = d_gaps[lv];
        for (int tk = 0; tk < gt; ++tk) {
            s_h[tid] = h;
            __syncthreads();
            h = rec_step_from_shared(tid, mb, s_h, wloc, wcross, ic, bh_i, tau_i, om_tau_i, h);
        }

        if (tid < P_DIM) {
            int src_p = s_pp[tid];
            s_x[tid] = (src_p < P_EXT) ? d_x1ext[lv * P_EXT + src_p] : 0.0f;
        }
        __syncthreads();
        float ux1 = 0.0f;
        for (int p = 0; p < P_DIM; ++p) ux1 += d_Uh[tid * P_DIM + p] * s_x[p];
        for (int tk = 0; tk < s1_ticks; ++tk) {
            s_h[tid] = h;
            __syncthreads();
            h = rec_step_from_shared(tid, mb, s_h, wloc, wcross, ic, bh_i + ux1, tau_i, om_tau_i, h);
        }

        block_sum4_to_shared(
            d_Wah[0 * H_DIM + tid] * h,
            d_Wah[1 * H_DIM + tid] * h,
            d_Wah[2 * H_DIM + tid] * h,
            d_Wah[3 * H_DIM + tid] * h,
            s_red4, s_slow, d_ba, 1
        );
        if (tid == 0) {
            s_fast1[0] = s_fast1[1] = s_fast1[2] = s_fast1[3] = 0.0f;
        }
        __syncthreads();
        sample_action_4_shared(s_slow, s_fast1, s_inv_act, d_draws1[lv], s_act1, s_p1);
        int a1_log = s_act1[0];
        if (a1_log == 2) probe_cnt += 1.0f;

        if (ablate_code == 2) {
            h = 0.0f;
        } else {
            for (int tk = 0; tk < delay_ticks; ++tk) {
                s_h[tid] = h;
                __syncthreads();
                h = rec_step_from_shared(tid, mb, s_h, wloc, wcross, ic, bh_i, tau_i, om_tau_i, h);
            }
        }

        if (tid < P_DIM) {
            int src_p = s_pp[tid];
            s_x[tid] = (src_p < P_EXT) ? d_x2cond[(lv * A_DIM + a1_log) * P_EXT + src_p] : 0.0f;
        }
        __syncthreads();
        float ux2 = 0.0f;
        for (int p = 0; p < P_DIM; ++p) ux2 += d_Uh[tid * P_DIM + p] * s_x[p];
        for (int tk = 0; tk < s2_ticks; ++tk) {
            s_h[tid] = h;
            __syncthreads();
            h = rec_step_from_shared(tid, mb, s_h, wloc, wcross, ic, bh_i + ux2, tau_i, om_tau_i, h);
        }

        h_ema = (v == 0) ? h : (0.82f * h_ema + 0.18f * h);
        float kn2 = dev_relu_key_64(h - h_ema, s_warp, tid);
        if (life == 0 && out_kn0 != nullptr) out_kn0[v * H_DIM + tid] = kn2;

        block_sum4_to_shared(
            d_Wah[0 * H_DIM + tid] * h,
            d_Wah[1 * H_DIM + tid] * h,
            d_Wah[2 * H_DIM + tid] * h,
            d_Wah[3 * H_DIM + tid] * h,
            s_red4, s_slow, d_ba, 1
        );
        if (fast_active) {
            block_sum4_vals(fc0 * kn2, fc1 * kn2, fc2 * kn2, fc3 * kn2, s_red4, s_fast);
        } else if (tid == 0) {
            s_fast[0] = s_fast[1] = s_fast[2] = s_fast[3] = 0.0f;
        }
        __syncthreads();
        sample_action_4_shared(s_slow, s_fast, s_inv_act, d_draws2[lv], s_act2, s_p2);
        int a2_log = s_act2[0];
        int a2_phys = s_act2[1];

        float hit2 = (a2_log == (int)d_tgt2cond[lv * A_DIM + a1_log]) ? 1.0f : 0.0f;
        acc_sum += hit2;
        float om = (float)d_isopp[lv];
        opp_hits += hit2 * om;
        opp_cnt += om;

        float r2 = 2.0f * hit2 - 1.0f;
        float p_slow_ch = slow_prob_chosen_4_shared(s_slow, a2_phys, &s_red4[0][0]);
        float u_v = fminf(1.40f, fmaxf(0.0f, 0.85f - r2 * (2.0f * p_slow_ch - 1.0f)));
        shock_ema = (v == 0) ? u_v : (0.85f * shock_ema + 0.15f * u_v);

        if (fast_active) {
            float alpha_f = use_meta_plasticity ? fmaxf(0.78f, fminf(0.85f, 0.85f - 0.05f * shock_ema)) : fixed_alpha_f;
            float eta_f = use_meta_plasticity ? fmaxf(0.30f, fminf(3.20f, 0.30f + 4.8f * fmaxf(0.0f, shock_ema - 0.28f))) : fixed_eta_f;

            block_sum4_vals(fc0 * kn2, fc1 * kn2, fc2 * kn2, fc3 * kn2, s_red4, s_fast);
            zero_sum_fast_target_4_shared(r2, a2_phys, s_p2, s_eff);
            fc0 = fc0 * alpha_f + 0.85f * (eta_f * s_eff[0] - s_fast[0]) * kn2;
            fc1 = fc1 * alpha_f + 0.85f * (eta_f * s_eff[1] - s_fast[1]) * kn2;
            fc2 = fc2 * alpha_f + 0.85f * (eta_f * s_eff[2] - s_fast[2]) * kn2;
            fc3 = fc3 * alpha_f + 0.85f * (eta_f * s_eff[3] - s_fast[3]) * kn2;
        }
    }

    if (tid == 0) {
        out_acc[life] = acc_sum;
        out_opp_hits[life] = opp_hits;
        out_opp_cnt[life] = opp_cnt;
        out_probe_cnt[life] = probe_cnt;
    }
}
"""
    )
    return src.encode("utf-8")


def _get_v4_functions(device: torch.device):
    dev_idx = 0 if device.index is None else int(device.index)
    return get_cached_nvrtc_functions(
        _V4_MODULES,
        (dev_idx, V4_H_DIM, V4_PORTS),
        device,
        _v4_continuous_kernel_source,
        b"self_evolving_v4.cu",
        (b"fused_v4_continuous_train_block", b"fused_v4_continuous_eval_batch"),
    )


def cuda_v4_continuous_available(device: torch.device | str | None = None) -> bool:
    """Return True if standalone B1 NVRTC kernels compile and load cleanly."""
    return check_nvrtc_available(device, _get_v4_functions)


class FusedV4ContinuousRunner(V4FusedRunnerBase):
    """Zero-spill NVRTC runner for Wave B1 continuous single-life train & batch eval."""

    _EVAL_LIFE_BUFS = ("ev_acc", "ev_opp_hits", "ev_opp_cnt", "ev_probe_cnt")

    def __init__(self, device: torch.device | str = "cuda") -> None:
        super().__init__(device, _get_v4_functions)
        self.out_stats = torch.zeros((6,), device=self.device, dtype=torch.float32)
        self._init_eval_life_buffers(64, self._EVAL_LIFE_BUFS)
        self._ensure_eval_kn0(32)

    @torch.no_grad()
    def train_block(
        self,
        params: dict[str, torch.Tensor],
        state: dict[str, Any],
        *,
        x1_ext: torch.Tensor,
        x2_cond_ext: torch.Tensor,
        r1_cond: torch.Tensor,
        tgt2_cond: torch.Tensor,
        gap_ticks: torch.Tensor,
        draws1: torch.Tensor,
        draws2: torch.Tensor,
        shuf_r1: torch.Tensor | None,
        shuf_r2: torch.Tensor | None,
        xi1: torch.Tensor | None,
        xi2: torch.Tensor | None,
        port_perm: torch.Tensor | None = None,
        action_perm: torch.Tensor | None = None,
        s1_ticks: int = 2,
        delay_ticks: int = 2,
        s2_ticks: int = 2,
        sigma_eff: float = 0.20,
        curiosity_mode: str = "temporal_lp",
        use_meta_plasticity: bool = True,
        fixed_alpha_f: float = 0.88,
        fixed_eta_f: float = 2.8,
        use_slow: bool = True,
        use_fast: bool = True,
    ) -> dict[str, torch.Tensor]:
        v_n = int(tgt2_cond.shape[0])
        curiosity_code = {"none": 0, "temporal_lp": 1, "pred_gain": 2, "var_curiosity": 3}.get(curiosity_mode, 0)
        param_ptrs, perm_ptrs, base_refs = self._pack_base_params(params, port_perm, action_perm)
        refs: list[Any] = [*base_refs]
        state_keys = ("h", "h_ema", "F", "W_pred", "mean_x", "mean_y", "mse_slow", "mse_fast", "cnt_a", "scalars")
        c_args = [
            *param_ptrs,
            *[ctypes.c_uint64(state[k].data_ptr()) for k in state_keys],
            _cptr(x1_ext, refs),
            _cptr(x2_cond_ext, refs),
            _cptr(r1_cond, refs),
            _cptr(tgt2_cond, refs, dtype=torch.long),
            _cptr(gap_ticks, refs, dtype=torch.int32),
            _cptr(draws1, refs),
            _cptr(draws2, refs),
            _cptr(shuf_r1, refs),
            _cptr(shuf_r2, refs),
            _cptr(xi1, refs),
            _cptr(xi2, refs),
            *perm_ptrs,
            *self._base_grad_ptrs(),
            ctypes.c_uint64(self.out_stats.data_ptr()),
            ctypes.c_int(v_n),
            ctypes.c_int(int(s1_ticks)),
            ctypes.c_int(int(delay_ticks)),
            ctypes.c_int(int(s2_ticks)),
            ctypes.c_float(float(sigma_eff)),
            ctypes.c_int(curiosity_code),
            ctypes.c_int(1 if use_meta_plasticity else 0),
            ctypes.c_float(float(fixed_alpha_f)),
            ctypes.c_float(float(fixed_eta_f)),
            ctypes.c_int(1 if use_slow else 0),
            ctypes.c_int(1 if use_fast else 0),
        ]
        _launch(self.backend, self.fn_train, (1, 1, 1), (V4_H_DIM, 1, 1), c_args, self.device)
        return {
            **self._base_grad_outputs(),
            "ep_hits2": self.out_stats[0],
            "ep_slow2_r": self.out_stats[1],
            "ep_probe": self.out_stats[2],
            "lp_peak": self.out_stats[3],
            "lp_boring_last": self.out_stats[4],
            "lp_probe_last": self.out_stats[5],
        }

    @torch.no_grad()
    def eval_batch(
        self,
        params: dict[str, torch.Tensor],
        *,
        x1_ext: torch.Tensor,
        x2_cond_ext: torch.Tensor,
        tgt2_cond: torch.Tensor,
        is_opp: torch.Tensor,
        gap_ticks: torch.Tensor,
        draws1: torch.Tensor,
        draws2: torch.Tensor,
        port_perm: torch.Tensor | None = None,
        action_perm: torch.Tensor | None = None,
        s1_ticks: int = 2,
        delay_ticks: int = 2,
        s2_ticks: int = 2,
        use_meta_plasticity: bool = True,
        fixed_alpha_f: float = 0.88,
        fixed_eta_f: float = 2.8,
        use_fast: bool = True,
        ablate: str | None = None,
        ctx_id: torch.Tensor | None = None,
    ) -> dict[str, float]:
        if ablate not in (None, "zero_F", "zero_h_delay"):
            raise ValueError(f"Unsupported ablation {ablate!r}")
        lives, visits = int(tgt2_cond.shape[0]), int(tgt2_cond.shape[1])
        self._ensure_eval_life_buffers(lives, self._EVAL_LIFE_BUFS)
        self._ensure_eval_kn0(visits)

        param_ptrs, perm_ptrs, base_refs = self._pack_base_params(params, port_perm, action_perm)
        refs: list[Any] = [*base_refs]
        ablate_code = 0 if ablate is None else (1 if ablate == "zero_F" else 2)
        fast_active = 1 if (use_fast and ablate != "zero_F") else 0

        c_args = [
            *param_ptrs,
            *perm_ptrs,
            _cptr(x1_ext, refs),
            _cptr(x2_cond_ext, refs),
            _cptr(tgt2_cond, refs, dtype=torch.long),
            _cptr(is_opp, refs, dtype=torch.int32),
            _cptr(gap_ticks, refs, dtype=torch.int32),
            _cptr(draws1, refs),
            _cptr(draws2, refs),
            ctypes.c_uint64(self.ev_acc.data_ptr()),
            ctypes.c_uint64(self.ev_opp_hits.data_ptr()),
            ctypes.c_uint64(self.ev_opp_cnt.data_ptr()),
            ctypes.c_uint64(self.ev_probe_cnt.data_ptr()),
            ctypes.c_uint64(self.ev_kn0.data_ptr()),
            ctypes.c_int(lives),
            ctypes.c_int(visits),
            ctypes.c_int(int(s1_ticks)),
            ctypes.c_int(int(delay_ticks)),
            ctypes.c_int(int(s2_ticks)),
            ctypes.c_int(1 if use_meta_plasticity else 0),
            ctypes.c_float(float(fixed_alpha_f)),
            ctypes.c_float(float(fixed_eta_f)),
            ctypes.c_int(fast_active),
            ctypes.c_int(ablate_code),
        ]
        _launch(self.backend, self.fn_eval, (lives, 1, 1), (V4_H_DIM, 1, 1), c_args, self.device)
        ctx_slice = ctx_id[0, 4:visits] if (ctx_id is not None and int(ctx_id.shape[1]) >= visits) else None
        cos_kn = self._compute_eval_cos_kn(4, visits, ctx_slice)
        denom = float(lives * visits)
        return {
            "acc": float(self.ev_acc[:lives].sum().item()) / denom,
            "opp_acc": float(self.ev_opp_hits[:lives].sum().item()) / max(1.0, float(self.ev_opp_cnt[:lives].sum().item())),
            "probe_rate": float(self.ev_probe_cnt[:lives].sum().item()) / denom,
            "cos_kn": cos_kn,
        }


def _v4_compress_kernel_source() -> bytes:
    src = (
        r"""
#define H_DIM 64
#define N_BLK 4
#define BLK_SZ 16
#define D_CROSS 8
#define P_DIM 20
#define P_EXT 18
#define A_DIM 4
#define EPS_V4 1e-4f
#define LOGIT_CAP 6.0f
#define V4_GAIN 2.5f

"""
        + V4_CUDA_BLOCK_SUM_64
        + r"""

__device__ __forceinline__ void block_sum4_to_shared(
    float v0, float v1, float v2, float v3,
    float s_red4[A_DIM][2],
    float* s_out4,
    const float* d_ba
) {
    unsigned int mask = 0xFFFFFFFFu;
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        v0 += __shfl_xor_sync(mask, v0, off);
        v1 += __shfl_xor_sync(mask, v1, off);
        v2 += __shfl_xor_sync(mask, v2, off);
        v3 += __shfl_xor_sync(mask, v3, off);
    }
    int tid = threadIdx.x;
    int wid = tid >> 5;
    if ((tid & 31) == 0) {
        s_red4[0][wid] = v0;
        s_red4[1][wid] = v1;
        s_red4[2][wid] = v2;
        s_red4[3][wid] = v3;
    }
    __syncthreads();
    if (tid == 0) {
        s_out4[0] = s_red4[0][0] + s_red4[0][1] + d_ba[0];
        s_out4[1] = s_red4[1][0] + s_red4[1][1] + d_ba[1];
        s_out4[2] = s_red4[2][0] + s_red4[2][1] + d_ba[2];
        s_out4[3] = s_red4[3][0] + s_red4[3][1] + d_ba[3];
    }
    __syncthreads();
}

"""
        + V4_CUDA_BLOCK_SUM4_VALS
        + r"""

__device__ __forceinline__ float dev_relu_key_64(float dv, float* s_warp) {
    float m = block_sum_64(dv, s_warp) * (1.0f / 64.0f);
    float a = fmaxf(0.0f, dv - m);
    float n2 = block_sum_64(a * a, s_warp);
    return a * rsqrtf(n2 + EPS_V4);
}

__device__ __forceinline__ void sample_action_4_shared(
    const float* s_slow,
    const float* s_fast,
    const int* s_inv_act,
    float draw_u,
    float eps_exp,
    int* s_out_log_phys,
    float* s_out_probs_phys
) {
    if (threadIdx.x == 0) {
        int i0 = s_inv_act[0], i1 = s_inv_act[1], i2 = s_inv_act[2], i3 = s_inv_act[3];
        float c0 = LOGIT_CAP * tanhf((V4_GAIN * (s_slow[i0] + s_fast[i0])) / LOGIT_CAP);
        float c1 = LOGIT_CAP * tanhf((V4_GAIN * (s_slow[i1] + s_fast[i1])) / LOGIT_CAP);
        float c2 = LOGIT_CAP * tanhf((V4_GAIN * (s_slow[i2] + s_fast[i2])) / LOGIT_CAP);
        float c3 = LOGIT_CAP * tanhf((V4_GAIN * (s_slow[i3] + s_fast[i3])) / LOGIT_CAP);
        float mx = fmaxf(fmaxf(c0, c1), fmaxf(c2, c3));
        float e0 = expf(c0 - mx), e1 = expf(c1 - mx), e2 = expf(c2 - mx), e3 = expf(c3 - mx);
        float inv_e = 1.0f / fmaxf(e0 + e1 + e2 + e3, 1e-8f);
        float p0 = e0 * inv_e, p1 = e1 * inv_e, p2 = e2 * inv_e, p3 = e3 * inv_e;
        if (eps_exp > 0.0f) {
            float keep = 1.0f - eps_exp;
            float u_add = 0.25f * eps_exp;
            p0 = keep * p0 + u_add;
            p1 = keep * p1 + u_add;
            p2 = keep * p2 + u_add;
            p3 = keep * p3 + u_add;
        }
        int act_log = 0;
        float cdf = p0;
        if (draw_u >= cdf) { act_log = 1; }
        cdf += p1;
        if (draw_u >= cdf) { act_log = 2; }
        cdf += p2;
        if (draw_u >= cdf) { act_log = 3; }
        s_out_log_phys[0] = act_log;
        s_out_log_phys[1] = s_inv_act[act_log];
        s_out_probs_phys[i0] = p0;
        s_out_probs_phys[i1] = p1;
        s_out_probs_phys[i2] = p2;
        s_out_probs_phys[i3] = p3;
    }
    __syncthreads();
}

__device__ __forceinline__ void zero_sum_slow_grad_4_shared(
    float r, int phys_act, const float* s_slow, float* s_m_out, float neg_mix
) {
    if (threadIdx.x == 0) {
        float c0 = LOGIT_CAP * tanhf((V4_GAIN * s_slow[0]) / LOGIT_CAP);
        float c1 = LOGIT_CAP * tanhf((V4_GAIN * s_slow[1]) / LOGIT_CAP);
        float c2 = LOGIT_CAP * tanhf((V4_GAIN * s_slow[2]) / LOGIT_CAP);
        float c3 = LOGIT_CAP * tanhf((V4_GAIN * s_slow[3]) / LOGIT_CAP);
        float mx = fmaxf(fmaxf(c0, c1), fmaxf(c2, c3));
        float e0 = expf(c0 - mx), e1 = expf(c1 - mx), e2 = expf(c2 - mx), e3 = expf(c3 - mx);
        float inv_e = 1.0f / fmaxf(e0 + e1 + e2 + e3, 1e-8f);
        s_m_out[0] = e0 * inv_e;
        s_m_out[1] = e1 * inv_e;
        s_m_out[2] = e2 * inv_e;
        s_m_out[3] = e3 * inv_e;
        float p_a = s_m_out[phys_act];
        if (r >= 0.0f) {
            #pragma unroll
            for (int a = 0; a < A_DIM; ++a) {
                s_m_out[a] = 2.0f * r * (((a == phys_act) ? 1.0f : 0.0f) - s_m_out[a]);
            }
        } else {
            float denom = fmaxf(1e-4f, 1.0f - p_a);
            float keep = 1.0f - neg_mix;
            float u_mix = neg_mix * (1.0f / (float)(A_DIM - 1));
            float s_neg = 0.0f;
            #pragma unroll
            for (int a = 0; a < A_DIM; ++a) {
                if (a != phys_act) {
                    float pn = s_m_out[a] / denom;
                    float wo = (neg_mix > 0.0f) ? (keep * pn + u_mix) : pn;
                    float val = -2.0f * r * p_a * wo;
                    s_m_out[a] = val;
                    s_neg += val;
                }
            }
            s_m_out[phys_act] = -s_neg;
        }
    }
    __syncthreads();
}

__device__ __forceinline__ float slow_prob_chosen_4_shared(
    const float* s_slow, int phys_act, float* s_tmp_scalar
) {
    if (threadIdx.x == 0) {
        float c0 = LOGIT_CAP * tanhf((V4_GAIN * s_slow[0]) / LOGIT_CAP);
        float c1 = LOGIT_CAP * tanhf((V4_GAIN * s_slow[1]) / LOGIT_CAP);
        float c2 = LOGIT_CAP * tanhf((V4_GAIN * s_slow[2]) / LOGIT_CAP);
        float c3 = LOGIT_CAP * tanhf((V4_GAIN * s_slow[3]) / LOGIT_CAP);
        float mx = fmaxf(fmaxf(c0, c1), fmaxf(c2, c3));
        float e0 = expf(c0 - mx), e1 = expf(c1 - mx), e2 = expf(c2 - mx), e3 = expf(c3 - mx);
        float inv_e = 1.0f / fmaxf(e0 + e1 + e2 + e3, 1e-8f);
        float p_ch = (phys_act == 0) ? (e0 * inv_e)
                   : ((phys_act == 1) ? (e1 * inv_e)
                   : ((phys_act == 2) ? (e2 * inv_e) : (e3 * inv_e)));
        s_tmp_scalar[0] = p_ch;
    }
    __syncthreads();
    float res = s_tmp_scalar[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ void zero_sum_fast_target_4_shared(
    float r, int phys_act, const float* s_probs_phys, float* s_tgt_out, float neg_mix
) {
    if (threadIdx.x == 0) {
        float other_sum = 0.0f;
        #pragma unroll
        for (int a = 0; a < A_DIM; ++a) {
            if (a != phys_act) other_sum += s_probs_phys[a];
        }
        float unif = 1.0f / (float)(A_DIM - 1);
        float neg_active = (r < 0.0f) ? neg_mix : 0.0f;
        if (other_sum > 1e-6f) {
            float inv_os = 1.0f / other_sum;
            #pragma unroll
            for (int a = 0; a < A_DIM; ++a) {
                if (a == phys_act) {
                    s_tgt_out[a] = r;
                } else {
                    float bw = s_probs_phys[a] * inv_os;
                    float ow = (neg_active > 0.0f) ? ((1.0f - neg_active) * bw + neg_active * unif) : bw;
                    s_tgt_out[a] = -r * ow;
                }
            }
        } else {
            #pragma unroll
            for (int a = 0; a < A_DIM; ++a) {
                if (a == phys_act) {
                    s_tgt_out[a] = r;
                } else {
                    float bw = (neg_mix > 0.0f) ? unif : 0.0f;
                    float ow = (neg_active > 0.0f) ? ((1.0f - neg_active) * bw + neg_active * unif) : bw;
                    s_tgt_out[a] = -r * ow;
                }
            }
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void acc_covh_tick(
    float h_val, float* s_h, float* out_covh, float* out_covh_dec, int tid
) {
    s_h[tid] = h_val;
    __syncthreads();
    for (int j = 0; j < H_DIM; ++j) {
        float vv = h_val * s_h[j];
        out_covh[tid * (H_DIM + 1) + j] += vv;
        if (out_covh_dec != nullptr) out_covh_dec[tid * (H_DIM + 1) + j] += vv;
    }
    out_covh[tid * (H_DIM + 1) + H_DIM] += h_val;
    if (out_covh_dec != nullptr) out_covh_dec[tid * (H_DIM + 1) + H_DIM] += h_val;
    if (tid == 0) {
        for (int j = 0; j < H_DIM; ++j) {
            float sv = s_h[j];
            out_covh[H_DIM * (H_DIM + 1) + j] += sv;
            if (out_covh_dec != nullptr) out_covh_dec[H_DIM * (H_DIM + 1) + j] += sv;
        }
        out_covh[H_DIM * (H_DIM + 1) + H_DIM] += 1.0f;
        if (out_covh_dec != nullptr) out_covh_dec[H_DIM * (H_DIM + 1) + H_DIM] += 1.0f;
    }
    __syncthreads();
}

__device__ __forceinline__ float rec_step_from_shared(
    int tid, int mb,
    const float* s_h,
    const float* wloc,
    const float* wcross,
    const int* ic,
    float bh_plus_ux_plus_vn,
    float tau_i,
    float om_tau_i,
    float h_prev
) {
    float acc = bh_plus_ux_plus_vn;
    int base_b = mb * BLK_SZ;
    #pragma unroll
    for (int j = 0; j < BLK_SZ; ++j) acc += wloc[j] * s_h[base_b + j];
    #pragma unroll
    for (int k = 0; k < D_CROSS; ++k) acc += wcross[k] * s_h[ic[k]];
    float res = om_tau_i * h_prev + tau_i * tanhf(acc);
    __syncthreads();
    return res;
}

extern "C" __global__ void fused_v4_compress_train_block(
    const float* __restrict__ d_Wloc,
    const float* __restrict__ d_Wcross,
    const long long* __restrict__ d_idxcross,
    const float* __restrict__ d_Uh,
    const float* __restrict__ d_bh,
    const float* __restrict__ d_Wah,
    const float* __restrict__ d_ba,
    const float* __restrict__ d_tau,
    float* __restrict__ d_h,
    float* __restrict__ d_hema,
    float* __restrict__ d_F,
    float* __restrict__ d_scalars,
    int* __restrict__ d_initflag,
    const float* __restrict__ d_x1ext,
    const float* __restrict__ d_x2ext,
    const long long* __restrict__ d_tgt,
    const int* __restrict__ d_gaps,
    const float* __restrict__ d_draws,
    const float* __restrict__ d_shufr,
    const float* __restrict__ d_xi1,
    const float* __restrict__ d_xi2,
    const int* __restrict__ d_pp,
    const int* __restrict__ d_ap,
    float* __restrict__ out_gwloc,
    float* __restrict__ out_gwcross,
    float* __restrict__ out_guh,
    float* __restrict__ out_gbh,
    float* __restrict__ out_gwah,
    float* __restrict__ out_gba,
    float* __restrict__ out_covx,
    float* __restrict__ out_covh,
    float* __restrict__ out_covh_dec,
    float* __restrict__ out_stats,
    int v_n,
    int s1_ticks,
    int delay_ticks,
    int s2_ticks,
    float sigma_eff,
    int use_meta_plasticity,
    float fixed_alpha_f,
    float fixed_eta_f,
    int use_slow,
    int use_fast
) {
    int tid = threadIdx.x;
    int mb = tid >> 4;
    int ul = tid & 15;

    __shared__ float s_h[H_DIM];
    __shared__ float s_hsum1[H_DIM];
    __shared__ float s_hsum2[H_DIM];
    __shared__ float s_warp[2];
    __shared__ float s_red4[A_DIM][2];
    __shared__ float s_x1[P_DIM];
    __shared__ float s_x2[P_DIM];
    __shared__ int s_pp[P_DIM];
    __shared__ int s_inv_act[A_DIM];
    __shared__ float s_slow[A_DIM];
    __shared__ float s_fast[A_DIM];
    __shared__ float s_p[A_DIM];
    __shared__ float s_m[A_DIM];
    __shared__ float s_eff[A_DIM];
    __shared__ float s_f2s[A_DIM];
    __shared__ int s_act[2];

    if (tid < P_DIM) {
        s_pp[tid] = (d_pp != nullptr) ? d_pp[tid] : tid;
        for (int j = 0; j < P_DIM; ++j) out_covx[tid * P_DIM + j] = 0.0f;
    }
    if (tid < A_DIM) {
        int a_mapped = (d_ap != nullptr) ? d_ap[tid] : tid;
        s_inv_act[a_mapped] = tid;
        out_gba[tid] = 0.0f;
    }
    for (int j = 0; j < BLK_SZ; ++j) out_gwloc[tid * BLK_SZ + j] = 0.0f;
    for (int k = 0; k < D_CROSS; ++k) out_gwcross[tid * D_CROSS + k] = 0.0f;
    for (int p = 0; p < P_DIM; ++p) out_guh[tid * P_DIM + p] = 0.0f;
    out_gbh[tid] = 0.0f;
    for (int a = 0; a < A_DIM; ++a) out_gwah[a * H_DIM + tid] = 0.0f;
    for (int j = 0; j <= H_DIM; ++j) {
        out_covh[tid * (H_DIM + 1) + j] = 0.0f;
        out_covh_dec[tid * (H_DIM + 1) + j] = 0.0f;
    }
    if (tid == 0) {
        for (int j = 0; j <= H_DIM; ++j) {
            out_covh[H_DIM * (H_DIM + 1) + j] = 0.0f;
            out_covh_dec[H_DIM * (H_DIM + 1) + j] = 0.0f;
        }
    }
    __syncthreads();

    float wloc[BLK_SZ];
    #pragma unroll
    for (int j = 0; j < BLK_SZ; ++j) {
        wloc[j] = d_Wloc[(mb * BLK_SZ + ul) * BLK_SZ + j];
    }
    float wcross[D_CROSS];
    int ic[D_CROSS];
    #pragma unroll
    for (int k = 0; k < D_CROSS; ++k) {
        wcross[k] = d_Wcross[tid * D_CROSS + k];
        ic[k] = (int)d_idxcross[tid * D_CROSS + k];
    }
    float fc0 = d_F[0 * H_DIM + tid];
    float fc1 = d_F[1 * H_DIM + tid];
    float fc2 = d_F[2 * H_DIM + tid];
    float fc3 = d_F[3 * H_DIM + tid];

    float bh_i = d_bh[tid];
    float tau_i = d_tau[tid];
    float om_tau_i = 1.0f - tau_i;
    float h = d_h[tid];
    float h_ema = d_hema[tid];

    float r_base = d_scalars[0];
    float slow_r_base = d_scalars[1];
    float r_ext_ema = d_scalars[2];
    float slow_r_ema = d_scalars[3];
    float shock_ema = d_scalars[4];
    int init_flag = d_initflag[0];

    float ep_hits = 0.0f;
    float ep_slow_r = 0.0f;

    for (int v = 0; v < v_n; ++v) {
        int gt = d_gaps[v];
        for (int tk = 0; tk < gt; ++tk) {
            s_h[tid] = h;
            __syncthreads();
            h = rec_step_from_shared(tid, mb, s_h, wloc, wcross, ic, bh_i, tau_i, om_tau_i, h);
        }

        if (tid < P_DIM) {
            int src_p = s_pp[tid];
            s_x1[tid] = (src_p < P_EXT) ? d_x1ext[v * P_EXT + src_p] : 0.0f;
        }
        __syncthreads();
        if (tid < P_DIM) {
            float x1v = (float)s1_ticks * s_x1[tid];
            for (int j = 0; j < P_DIM; ++j) out_covx[tid * P_DIM + j] += x1v * s_x1[j];
        }
        float ux1 = 0.0f;
        for (int p = 0; p < P_DIM; ++p) ux1 += d_Uh[tid * P_DIM + p] * s_x1[p];

        float vn1 = (use_slow && sigma_eff > 1e-4f && d_xi1 != nullptr) ? d_xi1[v * H_DIM + tid] : 0.0f;
        float vn2 = (use_slow && sigma_eff > 1e-4f && d_xi2 != nullptr) ? d_xi2[v * H_DIM + tid] : 0.0f;

        float h_sum1 = 0.0f;
        for (int tk = 0; tk < s1_ticks; ++tk) {
            float hp = h;
            h_sum1 += hp;
            acc_covh_tick(hp, s_h, out_covh, nullptr, tid);
            h = rec_step_from_shared(tid, mb, s_h, wloc, wcross, ic, bh_i + ux1 + vn1, tau_i, om_tau_i, hp);
        }
        for (int tk = 0; tk < delay_ticks; ++tk) {
            float hp = h;
            h_sum1 += hp;
            acc_covh_tick(hp, s_h, out_covh, nullptr, tid);
            h = rec_step_from_shared(tid, mb, s_h, wloc, wcross, ic, bh_i + vn1, tau_i, om_tau_i, hp);
        }
        s_hsum1[tid] = h_sum1;

        if (tid < P_DIM) {
            int src_p = s_pp[tid];
            s_x2[tid] = (src_p < P_EXT) ? d_x2ext[v * P_EXT + src_p] : 0.0f;
        }
        __syncthreads();
        if (tid < P_DIM) {
            float x2v = (float)s2_ticks * s_x2[tid];
            for (int j = 0; j < P_DIM; ++j) out_covx[tid * P_DIM + j] += x2v * s_x2[j];
        }
        float ux2 = 0.0f;
        for (int p = 0; p < P_DIM; ++p) ux2 += d_Uh[tid * P_DIM + p] * s_x2[p];

        float h_sum2 = 0.0f;
        for (int tk = 0; tk < s2_ticks; ++tk) {
            float hp = h;
            h_sum2 += hp;
            acc_covh_tick(hp, s_h, out_covh, nullptr, tid);
            h = rec_step_from_shared(tid, mb, s_h, wloc, wcross, ic, bh_i + ux2 + vn2, tau_i, om_tau_i, hp);
        }
        float h_dec = h;
        acc_covh_tick(h_dec, s_h, out_covh, out_covh_dec, tid);
        s_hsum2[tid] = h_sum2;
        __syncthreads();

        h_ema = (init_flag == 0) ? h_dec : (0.82f * h_ema + 0.18f * h_dec);
        float kn = dev_relu_key_64(h_dec - h_ema, s_warp);

        block_sum4_to_shared(
            d_Wah[0 * H_DIM + tid] * h_dec,
            d_Wah[1 * H_DIM + tid] * h_dec,
            d_Wah[2 * H_DIM + tid] * h_dec,
            d_Wah[3 * H_DIM + tid] * h_dec,
            s_red4, s_slow, d_ba
        );
        if (use_fast) {
            block_sum4_vals(fc0 * kn, fc1 * kn, fc2 * kn, fc3 * kn, s_red4, s_fast);
        } else if (tid == 0) {
            s_fast[0] = s_fast[1] = s_fast[2] = s_fast[3] = 0.0f;
        }
        __syncthreads();

        float eps_exp = (shock_ema > 0.45f) ? 0.06f : 0.0f;
        sample_action_4_shared(s_slow, s_fast, s_inv_act, d_draws[v], eps_exp, s_act, s_p);
        int a_log = s_act[0];
        int a_phys = s_act[1];

        float hit = (a_log == (int)d_tgt[v]) ? 1.0f : 0.0f;
        ep_hits += hit;
        float r_ext = (d_shufr != nullptr) ? d_shufr[v] : (2.0f * hit - 1.0f);

        int slow_act = 0;
        float best_s = s_slow[s_inv_act[0]];
        #pragma unroll
        for (int a = 1; a < A_DIM; ++a) {
            float val = s_slow[s_inv_act[a]];
            if (val > best_s) { best_s = val; slow_act = a; }
        }
        float r_slow = (slow_act == a_log) ? r_ext : -r_ext;
        ep_slow_r += r_slow;

        float adv_tot = r_ext - r_base;
        float adv_slow = r_slow - slow_r_base;
        r_base = 0.94f * r_base + 0.06f * r_ext;
        slow_r_base = 0.94f * slow_r_base + 0.06f * r_slow;
        r_ext_ema = 0.96f * r_ext_ema + 0.04f * r_ext;
        slow_r_ema = 0.975f * slow_r_ema + 0.025f * r_slow;

        float p_slow_ch = slow_prob_chosen_4_shared(s_slow, a_phys, &s_red4[0][0]);
        float u_v = fminf(1.40f, fmaxf(0.0f, 0.85f - r_ext * (2.0f * p_slow_ch - 1.0f)));
        shock_ema = (init_flag == 0) ? u_v : (0.85f * shock_ema + 0.15f * u_v);
        if (init_flag == 0) init_flag = 1;

        float alpha_f_eff = use_meta_plasticity ? fmaxf(0.78f, fminf(0.85f, 0.85f - 0.05f * shock_ema)) : fixed_alpha_f;
        float eta_f_eff = use_meta_plasticity ? fmaxf(0.30f, fminf(3.20f, 0.30f + 4.8f * fmaxf(0.0f, shock_ema - 0.28f))) : fixed_eta_f;

        if (tid == 0) s_f2s[0] = s_f2s[1] = s_f2s[2] = s_f2s[3] = 0.0f;
        __syncthreads();

        if (use_slow) {
            if (sigma_eff > 1e-4f) {
                float inv_sig = 1.0f / (2.5f * sigma_eff * sigma_eff);
                float sc = (0.5f * adv_tot + 0.5f * adv_slow) * inv_sig;
                float c1v = vn1 * sc;
                float c2v = vn2 * sc;
                int base_b = mb * BLK_SZ;
                for (int j = 0; j < BLK_SZ; ++j) {
                    out_gwloc[tid * BLK_SZ + j] += c1v * s_hsum1[base_b + j] + c2v * s_hsum2[base_b + j];
                }
                for (int k = 0; k < D_CROSS; ++k) {
                    out_gwcross[tid * D_CROSS + k] += c1v * s_hsum1[ic[k]] + c2v * s_hsum2[ic[k]];
                }
                for (int p = 0; p < P_DIM; ++p) {
                    out_guh[tid * P_DIM + p] += c1v * ((float)s1_ticks * s_x1[p]) + c2v * ((float)s2_ticks * s_x2[p]);
                }
                out_gbh[tid] += c1v * (float)(s1_ticks + delay_ticks) + c2v * (float)s2_ticks;
            }
            zero_sum_slow_grad_4_shared(r_ext, a_phys, s_slow, s_m, 0.25f);
        }

        if (use_fast) {
            block_sum4_vals(fc0 * kn, fc1 * kn, fc2 * kn, fc3 * kn, s_red4, s_fast);
            zero_sum_fast_target_4_shared(r_ext, a_phys, s_p, s_eff, 0.25f);
            fc0 = fc0 * alpha_f_eff + 0.85f * (eta_f_eff * s_eff[0] - s_fast[0]) * kn;
            fc1 = fc1 * alpha_f_eff + 0.85f * (eta_f_eff * s_eff[1] - s_fast[1]) * kn;
            fc2 = fc2 * alpha_f_eff + 0.85f * (eta_f_eff * s_eff[2] - s_fast[2]) * kn;
            fc3 = fc3 * alpha_f_eff + 0.85f * (eta_f_eff * s_eff[3] - s_fast[3]) * kn;

            if (use_slow && r_ext > 0.0f && r_ext_ema > 0.50f && slow_r_ema > 0.15f) {
                block_sum4_vals(fc0 * kn, fc1 * kn, fc2 * kn, fc3 * kn, s_red4, s_fast);
                if (tid == 0) {
                    #pragma unroll
                    for (int a = 0; a < A_DIM; ++a) {
                        float fv = s_fast[a];
                        float sgn = (fv > 0.0f) ? 1.0f : ((fv < 0.0f) ? -1.0f : 0.0f);
                        float room = fmaxf(0.0f, fminf(2.5f, 2.2f - sgn * s_slow[a])) / 2.5f;
                        s_f2s[a] = fmaxf(-2.0f, fminf(2.0f, fv)) * room;
                    }
                }
                __syncthreads();
            }
        }

        if (use_slow) {
            out_gwah[0 * H_DIM + tid] += s_m[0] * h_dec + 0.75f * s_f2s[0] * h_dec;
            out_gwah[1 * H_DIM + tid] += s_m[1] * h_dec + 0.75f * s_f2s[1] * h_dec;
            out_gwah[2 * H_DIM + tid] += s_m[2] * h_dec + 0.75f * s_f2s[2] * h_dec;
            out_gwah[3 * H_DIM + tid] += s_m[3] * h_dec + 0.75f * s_f2s[3] * h_dec;
            if (tid == 0) {
                out_gba[0] += s_m[0] + 0.75f * s_f2s[0];
                out_gba[1] += s_m[1] + 0.75f * s_f2s[1];
                out_gba[2] += s_m[2] + 0.75f * s_f2s[2];
                out_gba[3] += s_m[3] + 0.75f * s_f2s[3];
            }
        }
        __syncthreads();
    }

    if (use_fast) {
        fc0 *= 0.85f; fc1 *= 0.85f; fc2 *= 0.85f; fc3 *= 0.85f;
    }

    float inv_v = 1.0f / (float)v_n;
    for (int j = 0; j < BLK_SZ; ++j) out_gwloc[tid * BLK_SZ + j] *= inv_v;
    for (int k = 0; k < D_CROSS; ++k) out_gwcross[tid * D_CROSS + k] *= inv_v;
    for (int p = 0; p < P_DIM; ++p) out_guh[tid * P_DIM + p] *= inv_v;
    out_gbh[tid] *= inv_v;
    out_gwah[0 * H_DIM + tid] *= inv_v;
    out_gwah[1 * H_DIM + tid] *= inv_v;
    out_gwah[2 * H_DIM + tid] *= inv_v;
    out_gwah[3 * H_DIM + tid] *= inv_v;
    d_F[0 * H_DIM + tid] = fc0;
    d_F[1 * H_DIM + tid] = fc1;
    d_F[2 * H_DIM + tid] = fc2;
    d_F[3 * H_DIM + tid] = fc3;
    d_h[tid] = h;
    d_hema[tid] = h_ema;

    if (tid == 0) {
        out_gba[0] *= inv_v; out_gba[1] *= inv_v; out_gba[2] *= inv_v; out_gba[3] *= inv_v;
        d_scalars[0] = r_base;
        d_scalars[1] = slow_r_base;
        d_scalars[2] = r_ext_ema;
        d_scalars[3] = slow_r_ema;
        d_scalars[4] = shock_ema;
        d_initflag[0] = init_flag;
        out_stats[0] = ep_hits;
        out_stats[1] = ep_slow_r;
    }
}

extern "C" __global__ void fused_v4_compress_eval_batch(
    const float* __restrict__ d_Wloc,
    const float* __restrict__ d_Wcross,
    const long long* __restrict__ d_idxcross,
    const float* __restrict__ d_Uh,
    const float* __restrict__ d_bh,
    const float* __restrict__ d_Wah,
    const float* __restrict__ d_ba,
    const float* __restrict__ d_tau,
    const int* __restrict__ d_pp,
    const int* __restrict__ d_ap,
    const float* __restrict__ d_x1ext,
    const float* __restrict__ d_x2ext,
    const long long* __restrict__ d_tgt,
    const int* __restrict__ d_isopp,
    const int* __restrict__ d_gaps,
    const float* __restrict__ d_draws,
    float* __restrict__ out_acc,
    float* __restrict__ out_opp_hits,
    float* __restrict__ out_opp_cnt,
    float* __restrict__ out_kn0,
    int lives,
    int visits,
    int s1_ticks,
    int delay_ticks,
    int s2_ticks,
    int use_meta_plasticity,
    float fixed_alpha_f,
    float fixed_eta_f,
    int fast_active,
    int ablate_code
) {
    int life = blockIdx.x;
    if (life >= lives) return;
    int tid = threadIdx.x;
    int mb = tid >> 4;
    int ul = tid & 15;

    __shared__ float s_h[H_DIM];
    __shared__ float s_warp[2];
    __shared__ float s_red4[A_DIM][2];
    __shared__ float s_x[P_DIM];
    __shared__ int s_pp[P_DIM];
    __shared__ int s_inv_act[A_DIM];
    __shared__ float s_slow[A_DIM];
    __shared__ float s_fast[A_DIM];
    __shared__ float s_p[A_DIM];
    __shared__ float s_eff[A_DIM];
    __shared__ int s_act[2];

    if (tid < P_DIM) s_pp[tid] = (d_pp != nullptr) ? d_pp[tid] : tid;
    if (tid < A_DIM) {
        int am = (d_ap != nullptr) ? d_ap[tid] : tid;
        s_inv_act[am] = tid;
    }
    __syncthreads();

    float wloc[BLK_SZ];
    #pragma unroll
    for (int j = 0; j < BLK_SZ; ++j) {
        wloc[j] = d_Wloc[(mb * BLK_SZ + ul) * BLK_SZ + j];
    }
    float wcross[D_CROSS];
    int ic[D_CROSS];
    #pragma unroll
    for (int k = 0; k < D_CROSS; ++k) {
        wcross[k] = d_Wcross[tid * D_CROSS + k];
        ic[k] = (int)d_idxcross[tid * D_CROSS + k];
    }
    float fc0 = 0.0f, fc1 = 0.0f, fc2 = 0.0f, fc3 = 0.0f;

    float bh_i = d_bh[tid];
    float tau_i = d_tau[tid];
    float om_tau_i = 1.0f - tau_i;
    float h = 0.0f;
    float h_ema = 0.0f;
    float shock_ema = 0.0f;

    float acc_sum = 0.0f;
    float opp_hits = 0.0f;
    float opp_cnt = 0.0f;

    for (int v = 0; v < visits; ++v) {
        int lv = life * visits + v;
        int gt = d_gaps[lv];
        for (int tk = 0; tk < gt; ++tk) {
            s_h[tid] = h;
            __syncthreads();
            h = rec_step_from_shared(tid, mb, s_h, wloc, wcross, ic, bh_i, tau_i, om_tau_i, h);
        }

        if (tid < P_DIM) {
            int src_p = s_pp[tid];
            s_x[tid] = (src_p < P_EXT) ? d_x1ext[lv * P_EXT + src_p] : 0.0f;
        }
        __syncthreads();
        float ux1 = 0.0f;
        for (int p = 0; p < P_DIM; ++p) ux1 += d_Uh[tid * P_DIM + p] * s_x[p];
        for (int tk = 0; tk < s1_ticks; ++tk) {
            s_h[tid] = h;
            __syncthreads();
            h = rec_step_from_shared(tid, mb, s_h, wloc, wcross, ic, bh_i + ux1, tau_i, om_tau_i, h);
        }

        if (ablate_code == 2) {
            h = 0.0f;
        } else {
            for (int tk = 0; tk < delay_ticks; ++tk) {
                s_h[tid] = h;
                __syncthreads();
                h = rec_step_from_shared(tid, mb, s_h, wloc, wcross, ic, bh_i, tau_i, om_tau_i, h);
            }
        }

        if (tid < P_DIM) {
            int src_p = s_pp[tid];
            s_x[tid] = (src_p < P_EXT) ? d_x2ext[lv * P_EXT + src_p] : 0.0f;
        }
        __syncthreads();
        float ux2 = 0.0f;
        for (int p = 0; p < P_DIM; ++p) ux2 += d_Uh[tid * P_DIM + p] * s_x[p];
        for (int tk = 0; tk < s2_ticks; ++tk) {
            s_h[tid] = h;
            __syncthreads();
            h = rec_step_from_shared(tid, mb, s_h, wloc, wcross, ic, bh_i + ux2, tau_i, om_tau_i, h);
        }

        h_ema = (v == 0) ? h : (0.82f * h_ema + 0.18f * h);
        float kn = dev_relu_key_64(h - h_ema, s_warp);
        if (life == 0 && out_kn0 != nullptr) out_kn0[v * H_DIM + tid] = kn;

        block_sum4_to_shared(
            d_Wah[0 * H_DIM + tid] * h,
            d_Wah[1 * H_DIM + tid] * h,
            d_Wah[2 * H_DIM + tid] * h,
            d_Wah[3 * H_DIM + tid] * h,
            s_red4, s_slow, d_ba
        );
        if (fast_active) {
            block_sum4_vals(fc0 * kn, fc1 * kn, fc2 * kn, fc3 * kn, s_red4, s_fast);
        } else if (tid == 0) {
            s_fast[0] = s_fast[1] = s_fast[2] = s_fast[3] = 0.0f;
        }
        __syncthreads();

        sample_action_4_shared(s_slow, s_fast, s_inv_act, d_draws[lv], 0.0f, s_act, s_p);
        int a_log = s_act[0];
        int a_phys = s_act[1];

        float hit = (a_log == (int)d_tgt[lv]) ? 1.0f : 0.0f;
        acc_sum += hit;
        float om = (float)d_isopp[lv];
        opp_hits += hit * om;
        opp_cnt += om;

        float r_ext = 2.0f * hit - 1.0f;
        float p_slow_ch = slow_prob_chosen_4_shared(s_slow, a_phys, &s_red4[0][0]);
        float u_v = fminf(1.40f, fmaxf(0.0f, 0.85f - r_ext * (2.0f * p_slow_ch - 1.0f)));
        shock_ema = (v == 0) ? u_v : (0.85f * shock_ema + 0.15f * u_v);

        if (fast_active) {
            float alpha_f = use_meta_plasticity ? fmaxf(0.78f, fminf(0.85f, 0.85f - 0.05f * shock_ema)) : fixed_alpha_f;
            float eta_f = use_meta_plasticity ? fmaxf(0.30f, fminf(3.20f, 0.30f + 4.8f * fmaxf(0.0f, shock_ema - 0.28f))) : fixed_eta_f;

            block_sum4_vals(fc0 * kn, fc1 * kn, fc2 * kn, fc3 * kn, s_red4, s_fast);
            zero_sum_fast_target_4_shared(r_ext, a_phys, s_p, s_eff, 0.20f);
            fc0 = fc0 * alpha_f + 0.85f * (eta_f * s_eff[0] - s_fast[0]) * kn;
            fc1 = fc1 * alpha_f + 0.85f * (eta_f * s_eff[1] - s_fast[1]) * kn;
            fc2 = fc2 * alpha_f + 0.85f * (eta_f * s_eff[2] - s_fast[2]) * kn;
            fc3 = fc3 * alpha_f + 0.85f * (eta_f * s_eff[3] - s_fast[3]) * kn;
        }
    }

    if (tid == 0) {
        out_acc[life] = acc_sum;
        out_opp_hits[life] = opp_hits;
        out_opp_cnt[life] = opp_cnt;
    }
}
"""
    )
    return src.encode("utf-8")


def _get_v4_b2_functions(device: torch.device):
    dev_idx = 0 if device.index is None else int(device.index)
    return get_cached_nvrtc_functions(
        _V4_B2_MODULES,
        (dev_idx, V4_H_DIM, V4_PORTS),
        device,
        _v4_compress_kernel_source,
        b"self_evolving_v4_compress.cu",
        (b"fused_v4_compress_train_block", b"fused_v4_compress_eval_batch"),
    )


def cuda_v4_compress_available(device: torch.device | str | None = None) -> bool:
    """Return True if standalone B2 NVRTC kernels compile and load cleanly."""
    return check_nvrtc_available(device, _get_v4_b2_functions)


class FusedV4CompressRunner(V4FusedRunnerBase):
    """Zero-spill NVRTC runner for Wave B2 20-era compression train & eval."""

    _EVAL_LIFE_BUFS = ("ev_acc", "ev_opp_hits", "ev_opp_cnt")

    def __init__(self, device: torch.device | str = "cuda") -> None:
        super().__init__(device, _get_v4_b2_functions)
        self.out_cov_h_dec = torch.zeros((V4_H_DIM + 1, V4_H_DIM + 1), device=self.device, dtype=torch.float32)
        self.out_stats = torch.zeros((2,), device=self.device, dtype=torch.float32)
        self._init_eval_life_buffers(64, self._EVAL_LIFE_BUFS)
        self._ensure_eval_kn0(32)

    @torch.no_grad()
    def train_block(
        self,
        params: dict[str, torch.Tensor],
        state: dict[str, Any],
        *,
        x1_ext: torch.Tensor,
        x2_ext: torch.Tensor,
        tgt: torch.Tensor,
        gap_ticks: torch.Tensor,
        draws: torch.Tensor,
        shuf_r: torch.Tensor | None,
        xi1: torch.Tensor | None,
        xi2: torch.Tensor | None,
        port_perm: torch.Tensor | None = None,
        action_perm: torch.Tensor | None = None,
        s1_ticks: int = 2,
        delay_ticks: int = 2,
        s2_ticks: int = 2,
        sigma_eff: float = 0.20,
        use_meta_plasticity: bool = True,
        fixed_alpha_f: float = 0.88,
        fixed_eta_f: float = 2.8,
        use_slow: bool = True,
        use_fast: bool = True,
    ) -> dict[str, torch.Tensor]:
        v_n = int(tgt.shape[0])
        param_ptrs, perm_ptrs, base_refs = self._pack_base_params(params, port_perm, action_perm)
        refs: list[Any] = [*base_refs]
        state_keys = ("h", "h_ema", "F", "scalars", "init_flag")
        c_args = [
            *param_ptrs,
            *[ctypes.c_uint64(state[k].data_ptr()) for k in state_keys],
            _cptr(x1_ext, refs),
            _cptr(x2_ext, refs),
            _cptr(tgt, refs, dtype=torch.long),
            _cptr(gap_ticks, refs, dtype=torch.int32),
            _cptr(draws, refs),
            _cptr(shuf_r, refs),
            _cptr(xi1, refs),
            _cptr(xi2, refs),
            *perm_ptrs,
            *self._base_grad_ptrs(),
            ctypes.c_uint64(self.out_cov_h_dec.data_ptr()),
            ctypes.c_uint64(self.out_stats.data_ptr()),
            ctypes.c_int(v_n),
            ctypes.c_int(int(s1_ticks)),
            ctypes.c_int(int(delay_ticks)),
            ctypes.c_int(int(s2_ticks)),
            ctypes.c_float(float(sigma_eff)),
            ctypes.c_int(1 if use_meta_plasticity else 0),
            ctypes.c_float(float(fixed_alpha_f)),
            ctypes.c_float(float(fixed_eta_f)),
            ctypes.c_int(1 if use_slow else 0),
            ctypes.c_int(1 if use_fast else 0),
        ]
        _launch(self.backend, self.fn_train, (1, 1, 1), (V4_H_DIM, 1, 1), c_args, self.device)
        return {
            **self._base_grad_outputs(),
            "cov_h_dec": self.out_cov_h_dec,
            "ep_hits": self.out_stats[0],
            "ep_slow_r": self.out_stats[1],
        }

    @torch.no_grad()
    def eval_batch(
        self,
        params: dict[str, torch.Tensor],
        *,
        x1_ext: torch.Tensor,
        x2_ext: torch.Tensor,
        tgt: torch.Tensor,
        is_opp: torch.Tensor,
        gap_ticks: torch.Tensor,
        draws: torch.Tensor,
        port_perm: torch.Tensor | None = None,
        action_perm: torch.Tensor | None = None,
        s1_ticks: int = 2,
        delay_ticks: int = 2,
        s2_ticks: int = 2,
        use_meta_plasticity: bool = True,
        fixed_alpha_f: float = 0.88,
        fixed_eta_f: float = 2.8,
        use_fast: bool = True,
        ablate: str | None = None,
        ctx_id: torch.Tensor | None = None,
    ) -> dict[str, float]:
        if ablate not in (None, "zero_F", "zero_h_delay"):
            raise ValueError(f"Unsupported ablation {ablate!r}")
        lives, visits = int(tgt.shape[0]), int(tgt.shape[1])
        self._ensure_eval_life_buffers(lives, self._EVAL_LIFE_BUFS)
        self._ensure_eval_kn0(visits)

        param_ptrs, perm_ptrs, base_refs = self._pack_base_params(params, port_perm, action_perm)
        refs: list[Any] = [*base_refs]
        ablate_code = 0 if ablate is None else (1 if ablate == "zero_F" else 2)
        fast_active = 1 if (use_fast and ablate != "zero_F") else 0

        c_args = [
            *param_ptrs,
            *perm_ptrs,
            _cptr(x1_ext, refs),
            _cptr(x2_ext, refs),
            _cptr(tgt, refs, dtype=torch.long),
            _cptr(is_opp, refs, dtype=torch.int32),
            _cptr(gap_ticks, refs, dtype=torch.int32),
            _cptr(draws, refs),
            ctypes.c_uint64(self.ev_acc.data_ptr()),
            ctypes.c_uint64(self.ev_opp_hits.data_ptr()),
            ctypes.c_uint64(self.ev_opp_cnt.data_ptr()),
            ctypes.c_uint64(self.ev_kn0.data_ptr()),
            ctypes.c_int(lives),
            ctypes.c_int(visits),
            ctypes.c_int(int(s1_ticks)),
            ctypes.c_int(int(delay_ticks)),
            ctypes.c_int(int(s2_ticks)),
            ctypes.c_int(1 if use_meta_plasticity else 0),
            ctypes.c_float(float(fixed_alpha_f)),
            ctypes.c_float(float(fixed_eta_f)),
            ctypes.c_int(fast_active),
            ctypes.c_int(ablate_code),
        ]
        _launch(self.backend, self.fn_eval, (lives, 1, 1), (V4_H_DIM, 1, 1), c_args, self.device)
        ctx_slice = ctx_id[0, 4:visits] if (ctx_id is not None and int(ctx_id.shape[1]) >= visits) else None
        cos_kn = self._compute_eval_cos_kn(4, visits, ctx_slice)
        denom = float(lives * visits)
        return {
            "acc": float(self.ev_acc[:lives].sum().item()) / denom,
            "opp_acc": float(self.ev_opp_hits[:lives].sum().item()) / max(1.0, float(self.ev_opp_cnt[:lives].sum().item())),
            "cos_kn": cos_kn,
        }


def _v4_seq_kernel_source() -> bytes:
    src = (
        r"""
#define H_DIM 64
#define N_BLK 4
#define BLK_SZ 16
#define D_CROSS 8
#define P_DIM 20
#define P_EXT 18
#define A_DIM 4
#define MAX_H 3
#define EPS_V4 1e-4f
#define LOGIT_CAP 6.0f
#define SLOW_CAP 2.1f
#define V4_GAIN 2.5f

"""
        + V4_CUDA_BLOCK_SUM_64
        + r"""

__device__ __forceinline__ void block_sum4_to_shared(
    float v0, float v1, float v2, float v3,
    float s_red4[A_DIM][2],
    float* s_out4,
    const float* d_ba
) {
    unsigned int mask = 0xFFFFFFFFu;
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        v0 += __shfl_xor_sync(mask, v0, off);
        v1 += __shfl_xor_sync(mask, v1, off);
        v2 += __shfl_xor_sync(mask, v2, off);
        v3 += __shfl_xor_sync(mask, v3, off);
    }
    int tid = threadIdx.x;
    int wid = tid >> 5;
    if ((tid & 31) == 0) {
        s_red4[0][wid] = v0;
        s_red4[1][wid] = v1;
        s_red4[2][wid] = v2;
        s_red4[3][wid] = v3;
    }
    __syncthreads();
    if (tid == 0) {
        s_out4[0] = SLOW_CAP * tanhf((s_red4[0][0] + s_red4[0][1] + d_ba[0]) / SLOW_CAP);
        s_out4[1] = SLOW_CAP * tanhf((s_red4[1][0] + s_red4[1][1] + d_ba[1]) / SLOW_CAP);
        s_out4[2] = SLOW_CAP * tanhf((s_red4[2][0] + s_red4[2][1] + d_ba[2]) / SLOW_CAP);
        s_out4[3] = SLOW_CAP * tanhf((s_red4[3][0] + s_red4[3][1] + d_ba[3]) / SLOW_CAP);
    }
    __syncthreads();
}

"""
        + V4_CUDA_BLOCK_SUM4_VALS
        + r"""

__device__ __forceinline__ float dev_relu_key_64(float dv, float* s_warp) {
    float m = block_sum_64(dv, s_warp) * (1.0f / 64.0f);
    float a = fmaxf(0.0f, dv - m);
    float n2 = block_sum_64(a * a, s_warp);
    return a * rsqrtf(n2 + EPS_V4);
}

__device__ __forceinline__ void sample_action_4_shared(
    const float* s_slow,
    const float* s_fast,
    const int* s_inv_act,
    float draw_u,
    float eps_exp,
    int* s_out_log_phys,
    float* s_out_slow_p
) {
    if (threadIdx.x == 0) {
        int i0 = s_inv_act[0], i1 = s_inv_act[1], i2 = s_inv_act[2], i3 = s_inv_act[3];
        float c0 = LOGIT_CAP * tanhf((V4_GAIN * (s_slow[i0] + s_fast[i0])) / LOGIT_CAP);
        float c1 = LOGIT_CAP * tanhf((V4_GAIN * (s_slow[i1] + s_fast[i1])) / LOGIT_CAP);
        float c2 = LOGIT_CAP * tanhf((V4_GAIN * (s_slow[i2] + s_fast[i2])) / LOGIT_CAP);
        float c3 = LOGIT_CAP * tanhf((V4_GAIN * (s_slow[i3] + s_fast[i3])) / LOGIT_CAP);
        float mx = fmaxf(fmaxf(c0, c1), fmaxf(c2, c3));
        float e0 = expf(c0 - mx), e1 = expf(c1 - mx), e2 = expf(c2 - mx), e3 = expf(c3 - mx);
        float inv_e = 1.0f / fmaxf(e0 + e1 + e2 + e3, 1e-8f);
        float p0 = e0 * inv_e, p1 = e1 * inv_e, p2 = e2 * inv_e, p3 = e3 * inv_e;
        if (eps_exp > 0.0f) {
            float keep = 1.0f - eps_exp;
            float u_add = 0.25f * eps_exp;
            p0 = keep * p0 + u_add;
            p1 = keep * p1 + u_add;
            p2 = keep * p2 + u_add;
            p3 = keep * p3 + u_add;
        }
        int act_log = 0;
        float cdf = p0;
        if (draw_u >= cdf) { act_log = 1; }
        cdf += p1;
        if (draw_u >= cdf) { act_log = 2; }
        cdf += p2;
        if (draw_u >= cdf) { act_log = 3; }
        s_out_log_phys[0] = act_log;
        s_out_log_phys[1] = s_inv_act[act_log];

        float sc0 = LOGIT_CAP * tanhf((V4_GAIN * s_slow[0]) / LOGIT_CAP);
        float sc1 = LOGIT_CAP * tanhf((V4_GAIN * s_slow[1]) / LOGIT_CAP);
        float sc2 = LOGIT_CAP * tanhf((V4_GAIN * s_slow[2]) / LOGIT_CAP);
        float sc3 = LOGIT_CAP * tanhf((V4_GAIN * s_slow[3]) / LOGIT_CAP);
        float smx = fmaxf(fmaxf(sc0, sc1), fmaxf(sc2, sc3));
        float se0 = expf(sc0 - smx), se1 = expf(sc1 - smx), se2 = expf(sc2 - smx), se3 = expf(sc3 - smx);
        float sinv = 1.0f / fmaxf(se0 + se1 + se2 + se3, 1e-8f);
        s_out_slow_p[0] = se0 * sinv;
        s_out_slow_p[1] = se1 * sinv;
        s_out_slow_p[2] = se2 * sinv;
        s_out_slow_p[3] = se3 * sinv;

        int slow_act = 0;
        float best_s = s_slow[i0];
        if (s_slow[i1] > best_s) { best_s = s_slow[i1]; slow_act = 1; }
        if (s_slow[i2] > best_s) { best_s = s_slow[i2]; slow_act = 2; }
        if (s_slow[i3] > best_s) { slow_act = 3; }
        s_out_log_phys[2] = slow_act;
    }
    __syncthreads();
}

__device__ __forceinline__ void zero_sum_reinforce_grad_from_p(
    float adv, int phys_act, const float* s_slow_p, float* s_m_out
) {
    if (threadIdx.x == 0) {
        #pragma unroll
        for (int a = 0; a < A_DIM; ++a) {
            float oh = (a == phys_act) ? 1.0f : 0.0f;
            float p_grad = 0.85f * s_slow_p[a] + 0.0375f;
            s_m_out[a] = 2.0f * adv * (oh - p_grad);
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void zero_sum_fast_target_4_shared(
    float r, int phys_act, const float* s_slow_p, float* s_tgt_out, float neg_mix
) {
    if (threadIdx.x == 0) {
        float other_sum = 0.0f;
        #pragma unroll
        for (int a = 0; a < A_DIM; ++a) {
            if (a != phys_act) other_sum += s_slow_p[a];
        }
        float unif = 1.0f / (float)(A_DIM - 1);
        float neg_active = (r < 0.0f) ? neg_mix : 0.0f;
        if (other_sum > 1e-6f) {
            float inv_os = 1.0f / other_sum;
            #pragma unroll
            for (int a = 0; a < A_DIM; ++a) {
                if (a == phys_act) {
                    s_tgt_out[a] = r;
                } else {
                    float bw = s_slow_p[a] * inv_os;
                    float ow = (neg_active > 0.0f) ? ((1.0f - neg_active) * bw + neg_active * unif) : bw;
                    s_tgt_out[a] = -r * ow;
                }
            }
        } else {
            #pragma unroll
            for (int a = 0; a < A_DIM; ++a) {
                if (a == phys_act) {
                    s_tgt_out[a] = r;
                } else {
                    float bw = (neg_mix > 0.0f) ? unif : 0.0f;
                    float ow = (neg_active > 0.0f) ? ((1.0f - neg_active) * bw + neg_active * unif) : bw;
                    s_tgt_out[a] = -r * ow;
                }
            }
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void acc_covh_tick(
    float h_val, float* s_h, float* out_covh, float* out_covh_dec, int tid
) {
    s_h[tid] = h_val;
    __syncthreads();
    for (int j = 0; j < H_DIM; ++j) {
        float vv = h_val * s_h[j];
        out_covh[tid * (H_DIM + 1) + j] += vv;
        if (out_covh_dec != nullptr) out_covh_dec[tid * (H_DIM + 1) + j] += vv;
    }
    out_covh[tid * (H_DIM + 1) + H_DIM] += h_val;
    if (out_covh_dec != nullptr) out_covh_dec[tid * (H_DIM + 1) + H_DIM] += h_val;
    if (tid == 0) {
        for (int j = 0; j < H_DIM; ++j) {
            float sv = s_h[j];
            out_covh[H_DIM * (H_DIM + 1) + j] += sv;
            if (out_covh_dec != nullptr) out_covh_dec[H_DIM * (H_DIM + 1) + j] += sv;
        }
        out_covh[H_DIM * (H_DIM + 1) + H_DIM] += 1.0f;
        if (out_covh_dec != nullptr) out_covh_dec[H_DIM * (H_DIM + 1) + H_DIM] += 1.0f;
    }
    __syncthreads();
}

__device__ __forceinline__ float rec_step_from_shared(
    int tid, int mb,
    const float* s_h,
    const float* wloc,
    const float* wcross,
    const int* ic,
    float bh_plus_ux_plus_vn,
    float tau_i,
    float om_tau_i,
    float h_prev
) {
    float acc = bh_plus_ux_plus_vn;
    int base_b = mb * BLK_SZ;
    #pragma unroll
    for (int j = 0; j < BLK_SZ; ++j) acc += wloc[j] * s_h[base_b + j];
    #pragma unroll
    for (int k = 0; k < D_CROSS; ++k) acc += wcross[k] * s_h[ic[k]];
    float res = om_tau_i * h_prev + tau_i * tanhf(acc);
    __syncthreads();
    return res;
}

extern "C" __global__ void fused_v4_seq_train_block(
    const float* __restrict__ d_Wloc,
    const float* __restrict__ d_Wcross,
    const long long* __restrict__ d_idxcross,
    const float* __restrict__ d_Uh,
    const float* __restrict__ d_bh,
    const float* __restrict__ d_Wah,
    const float* __restrict__ d_ba,
    const float* __restrict__ d_tau,
    float* __restrict__ d_h,
    float* __restrict__ d_hema,
    float* __restrict__ d_F,
    float* __restrict__ d_scalars,
    float* __restrict__ d_rprev,
    int* __restrict__ d_initflag,
    const float* __restrict__ d_xext,
    const long long* __restrict__ d_tgt,
    const int* __restrict__ d_gaps,
    const float* __restrict__ d_draws,
    const float* __restrict__ d_shufr,
    const float* __restrict__ d_xi,
    const int* __restrict__ d_pp,
    const int* __restrict__ d_ap,
    float* __restrict__ out_gwloc,
    float* __restrict__ out_gwcross,
    float* __restrict__ out_guh,
    float* __restrict__ out_gbh,
    float* __restrict__ out_gwah,
    float* __restrict__ out_gba,
    float* __restrict__ out_covx,
    float* __restrict__ out_covh,
    float* __restrict__ out_covh_dec,
    float* __restrict__ out_stats,
    int v_n,
    int h_steps,
    int s_ticks,
    int delay_ticks,
    float sigma_eff,
    float elig_gamma,
    int multi_step,
    int use_meta_plasticity,
    float fixed_gate_f,
    float fixed_eta_f,
    int use_slow,
    int use_fast
) {
    int tid = threadIdx.x;
    int mb = tid >> 4;
    int ul = tid & 15;

    __shared__ float s_h[H_DIM];
    __shared__ float sh_hsum[MAX_H][H_DIM];
    __shared__ float sh_hdec[MAX_H][H_DIM];
    __shared__ float sh_vn[MAX_H][H_DIM];
    __shared__ float sh_kn[MAX_H][H_DIM];
    __shared__ float sh_x[MAX_H][P_DIM];
    __shared__ float sh_fk[MAX_H][A_DIM];
    __shared__ float sh_slow_phys[MAX_H][A_DIM];
    __shared__ float sh_slow_p[MAX_H][A_DIM];
    __shared__ int sh_alog[MAX_H];
    __shared__ int sh_aphys[MAX_H];
    __shared__ int sh_slowact[MAX_H];

    __shared__ float s_warp[2];
    __shared__ float s_red4[A_DIM][2];
    __shared__ int s_pp[P_DIM];
    __shared__ int s_inv_act[A_DIM];
    __shared__ int s_p19;
    __shared__ float s_slow[A_DIM];
    __shared__ float s_fast[A_DIM];
    __shared__ float s_sp[A_DIM];
    __shared__ float s_m[A_DIM];
    __shared__ float s_eff[A_DIM];
    __shared__ float s_f2s[A_DIM];
    __shared__ int s_act[3];

    if (tid < P_DIM) {
        int mapped = (d_pp != nullptr) ? d_pp[tid] : tid;
        s_pp[tid] = mapped;
        if (mapped == (P_DIM - 1)) s_p19 = tid;
        for (int j = 0; j < P_DIM; ++j) out_covx[tid * P_DIM + j] = 0.0f;
    }
    if (tid < A_DIM) {
        int a_mapped = (d_ap != nullptr) ? d_ap[tid] : tid;
        s_inv_act[a_mapped] = tid;
        out_gba[tid] = 0.0f;
    }
    for (int j = 0; j < BLK_SZ; ++j) out_gwloc[tid * BLK_SZ + j] = 0.0f;
    for (int k = 0; k < D_CROSS; ++k) out_gwcross[tid * D_CROSS + k] = 0.0f;
    for (int p = 0; p < P_DIM; ++p) out_guh[tid * P_DIM + p] = 0.0f;
    out_gbh[tid] = 0.0f;
    for (int a = 0; a < A_DIM; ++a) out_gwah[a * H_DIM + tid] = 0.0f;
    for (int j = 0; j <= H_DIM; ++j) {
        out_covh[tid * (H_DIM + 1) + j] = 0.0f;
        out_covh_dec[tid * (H_DIM + 1) + j] = 0.0f;
    }
    if (tid == 0) {
        for (int j = 0; j <= H_DIM; ++j) {
            out_covh[H_DIM * (H_DIM + 1) + j] = 0.0f;
            out_covh_dec[H_DIM * (H_DIM + 1) + j] = 0.0f;
        }
    }
    __syncthreads();

    float wloc[BLK_SZ];
    #pragma unroll
    for (int j = 0; j < BLK_SZ; ++j) {
        wloc[j] = d_Wloc[(mb * BLK_SZ + ul) * BLK_SZ + j];
    }
    float wcross[D_CROSS];
    int ic[D_CROSS];
    #pragma unroll
    for (int k = 0; k < D_CROSS; ++k) {
        wcross[k] = d_Wcross[tid * D_CROSS + k];
        ic[k] = (int)d_idxcross[tid * D_CROSS + k];
    }
    float fc0 = d_F[0 * H_DIM + tid];
    float fc1 = d_F[1 * H_DIM + tid];
    float fc2 = d_F[2 * H_DIM + tid];
    float fc3 = d_F[3 * H_DIM + tid];

    float bh_i = d_bh[tid];
    float tau_i = d_tau[tid];
    float om_tau_i = 1.0f - tau_i;
    float h = d_h[tid];
    float h_ema = d_hema[tid];

    float r_base = d_scalars[0];
    float slow_r_base = d_scalars[1];
    float r_ext_ema = d_scalars[2];
    float slow_r_ema = d_scalars[3];
    float shock_ema = d_scalars[4];
    float r_fast_base = d_scalars[5];
    float r_ext_prev = d_rprev[0];
    int init_flag = d_initflag[0];
    int p19_idx = s_p19;
    float uh_p19 = d_Uh[tid * P_DIM + p19_idx];

    float ep_hits = 0.0f;
    float ep_slow_r = 0.0f;
    float ep_ext_sum = 0.0f;

    for (int v = 0; v < v_n; ++v) {
        int gt = d_gaps[v];
        float ux_gap = (fabsf(r_ext_prev) > 0.0f) ? (uh_p19 * r_ext_prev) : 0.0f;
        for (int tk = 0; tk < gt; ++tk) {
            s_h[tid] = h;
            __syncthreads();
            h = rec_step_from_shared(tid, mb, s_h, wloc, wcross, ic, bh_i + ux_gap, tau_i, om_tau_i, h);
        }

        float eps_exp = (shock_ema > 0.40f) ? 0.06f : 0.0f;

        for (int s = 0; s < h_steps; ++s) {
            if (s > 0) {
                float vn_prev = sh_vn[s - 1][tid];
                float hd_prev = 0.0f;
                for (int tk = 0; tk < delay_ticks; ++tk) {
                    float hp = h;
                    hd_prev += hp;
                    acc_covh_tick(hp, s_h, out_covh, nullptr, tid);
                    h = rec_step_from_shared(tid, mb, s_h, wloc, wcross, ic, bh_i + vn_prev, tau_i, om_tau_i, hp);
                }
                sh_hsum[s - 1][tid] += hd_prev;
                __syncthreads();
            }

            if (tid < P_DIM) {
                int src_p = s_pp[tid];
                float xv = 0.0f;
                if (src_p < P_EXT) {
                    xv = d_xext[(v * h_steps + s) * P_EXT + src_p];
                } else if (src_p == (P_DIM - 2)) {
                    xv = 1.0f;
                } else {
                    xv = (s == 0) ? r_ext_prev : 0.0f;
                }
                sh_x[s][tid] = xv;
            }
            __syncthreads();
            if (tid < P_DIM) {
                float xsv = (float)s_ticks * sh_x[s][tid];
                for (int j = 0; j < P_DIM; ++j) out_covx[tid * P_DIM + j] += xsv * sh_x[s][j];
            }
            float ux = 0.0f;
            for (int p = 0; p < P_DIM; ++p) ux += d_Uh[tid * P_DIM + p] * sh_x[s][p];

            float vn = (use_slow && sigma_eff > 1e-4f && d_xi != nullptr)
                ? d_xi[(v * h_steps + s) * H_DIM + tid]
                : 0.0f;
            sh_vn[s][tid] = vn;

            float h_sum = 0.0f;
            for (int tk = 0; tk < s_ticks; ++tk) {
                float hp = h;
                h_sum += hp;
                acc_covh_tick(hp, s_h, out_covh, nullptr, tid);
                h = rec_step_from_shared(tid, mb, s_h, wloc, wcross, ic, bh_i + ux + vn, tau_i, om_tau_i, hp);
            }
            float h_dec = h;
            acc_covh_tick(h_dec, s_h, out_covh, out_covh_dec, tid);
            sh_hsum[s][tid] = h_sum;
            sh_hdec[s][tid] = h_dec;

            h_ema = (init_flag == 0 && s == 0) ? h_dec : (0.82f * h_ema + 0.18f * h_dec);
            float kn = dev_relu_key_64(h_dec - h_ema, s_warp);
            sh_kn[s][tid] = kn;

            block_sum4_to_shared(
                d_Wah[0 * H_DIM + tid] * h_dec,
                d_Wah[1 * H_DIM + tid] * h_dec,
                d_Wah[2 * H_DIM + tid] * h_dec,
                d_Wah[3 * H_DIM + tid] * h_dec,
                s_red4, s_slow, d_ba
            );
            if (use_fast) {
                block_sum4_vals(fc0 * kn, fc1 * kn, fc2 * kn, fc3 * kn, s_red4, s_fast);
            } else if (tid == 0) {
                s_fast[0] = s_fast[1] = s_fast[2] = s_fast[3] = 0.0f;
            }
            __syncthreads();

            sample_action_4_shared(
                s_slow, s_fast, s_inv_act, d_draws[v * h_steps + s], eps_exp, s_act, s_sp
            );
            if (tid == 0) {
                sh_alog[s] = s_act[0];
                sh_aphys[s] = s_act[1];
                sh_slowact[s] = s_act[2];
                #pragma unroll
                for (int a = 0; a < A_DIM; ++a) {
                    sh_fk[s][a] = s_fast[a];
                    sh_slow_phys[s][a] = s_slow[a];
                    sh_slow_p[s][a] = s_sp[a];
                }
            }
            __syncthreads();
        }

        int hits = 0;
        int match_cnt = 0;
        float p_slow_sum = 0.0f;
        for (int s = 0; s < h_steps; ++s) {
            if (sh_alog[s] == (int)d_tgt[v * h_steps + s]) hits += 1;
            if (sh_slowact[s] == sh_alog[s]) match_cnt += 1;
            p_slow_sum += sh_slow_p[s][sh_aphys[s]];
        }
        float exact = (hits == h_steps) ? 1.0f : 0.0f;
        ep_hits += exact;
        float frac = (float)hits / (float)h_steps;
        float miss_frac = (float)(h_steps - hits) / (float)h_steps;
        float r_lin = (d_shufr != nullptr) ? d_shufr[v] : (2.0f * frac - 1.0f);
        float r_term = (d_shufr != nullptr) ? d_shufr[v] : ((hits == h_steps) ? 1.0f : -(miss_frac * miss_frac));
        ep_ext_sum += r_term;

        float r_slow;
        if (match_cnt == h_steps) {
            r_slow = r_term;
        } else if (r_term > 0.0f) {
            r_slow = -r_term * (1.0f - 2.0f * ((float)match_cnt / (float)h_steps));
        } else {
            r_slow = r_term * ((float)match_cnt / (float)h_steps);
        }
        ep_slow_r += r_slow;

        float adv_tot = r_lin - r_base;
        float adv_slow = r_slow - slow_r_base;
        float m_sig = adv_tot;

        r_base = 0.94f * r_base + 0.06f * r_lin;
        slow_r_base = 0.94f * slow_r_base + 0.06f * r_slow;
        r_fast_base = 0.85f * r_fast_base + 0.15f * r_term;
        r_ext_ema = 0.96f * r_ext_ema + 0.04f * r_term;
        slow_r_ema = 0.975f * slow_r_ema + 0.025f * r_slow;
        r_ext_prev = r_term;

        float p_slow_chain = p_slow_sum / (float)h_steps;
        float u_v = fminf(1.40f, fmaxf(0.0f, 0.85f - r_term * (2.0f * p_slow_chain - 1.0f)));
        shock_ema = (init_flag == 0) ? u_v : (0.85f * shock_ema + 0.15f * u_v);
        if (init_flag == 0) init_flag = 1;

        float gate_eff = use_meta_plasticity
            ? fmaxf(0.70f, fminf(1.65f, 0.70f + 1.40f * fmaxf(0.0f, shock_ema - 0.25f)))
            : fixed_gate_f;
        float eta_f_eff = use_meta_plasticity
            ? fmaxf(0.50f, fminf(3.20f, 0.50f + 4.50f * fmaxf(0.0f, shock_ema - 0.25f)))
            : fixed_eta_f;

        int k_start = multi_step ? 0 : (h_steps - 1);
        if (use_slow) {
            float inv_sig = (sigma_eff > 1e-4f) ? (1.0f / (2.5f * sigma_eff * sigma_eff)) : 0.0f;
            float sc_base = (0.5f * adv_tot + 0.5f * adv_slow) * inv_sig;
            for (int s = k_start; s < h_steps; ++s) {
                float w_el = powf(elig_gamma, (float)(h_steps - 1 - s));
                if (sigma_eff > 1e-4f) {
                    float sc = w_el * sc_base;
                    float vn_s = sh_vn[s][tid];
                    float c_v = vn_s * sc;
                    int base_b = mb * BLK_SZ;
                    for (int j = 0; j < BLK_SZ; ++j) {
                        out_gwloc[tid * BLK_SZ + j] += c_v * sh_hsum[s][base_b + j];
                    }
                    for (int k = 0; k < D_CROSS; ++k) {
                        out_gwcross[tid * D_CROSS + k] += c_v * sh_hsum[s][ic[k]];
                    }
                    for (int p = 0; p < P_DIM; ++p) {
                        out_guh[tid * P_DIM + p] += c_v * ((float)s_ticks * sh_x[s][p]);
                    }
                    int extra_d = (s < h_steps - 1) ? delay_ticks : 0;
                    out_gbh[tid] += c_v * (float)(s_ticks + extra_d);
                }
                zero_sum_reinforce_grad_from_p(m_sig, sh_aphys[s], sh_slow_p[s], s_m);
                float hdec_s = sh_hdec[s][tid];
                out_gwah[0 * H_DIM + tid] += w_el * s_m[0] * hdec_s;
                out_gwah[1 * H_DIM + tid] += w_el * s_m[1] * hdec_s;
                out_gwah[2 * H_DIM + tid] += w_el * s_m[2] * hdec_s;
                out_gwah[3 * H_DIM + tid] += w_el * s_m[3] * hdec_s;
                if (tid == 0) {
                    out_gba[0] += w_el * s_m[0];
                    out_gba[1] += w_el * s_m[1];
                    out_gba[2] += w_el * s_m[2];
                    out_gba[3] += w_el * s_m[3];
                }
                __syncthreads();
            }
        }

        if (use_fast) {
            float sgn_r = (r_term > 0.0f) ? 1.0f : ((r_term < 0.0f) ? -1.0f : 0.0f);
            float tr_ck = 0.0f;
            float eu0 = 0.0f, eu1 = 0.0f, eu2 = 0.0f, eu3 = 0.0f;
            float fck0 = 0.0f, fck1 = 0.0f, fck2 = 0.0f, fck3 = 0.0f;
            for (int s = k_start; s < h_steps; ++s) {
                float w_el = powf(elig_gamma, (float)(h_steps - 1 - s));
                float k_val = sh_kn[s][tid];
                float kn_n2 = block_sum_64(k_val * k_val, s_warp);
                tr_ck += w_el * kn_n2;
                zero_sum_fast_target_4_shared(sgn_r, sh_aphys[s], sh_slow_p[s], s_eff, 0.02f);
                eu0 += w_el * s_eff[0] * k_val;
                eu1 += w_el * s_eff[1] * k_val;
                eu2 += w_el * s_eff[2] * k_val;
                eu3 += w_el * s_eff[3] * k_val;
                fck0 += w_el * sh_fk[s][0] * k_val;
                fck1 += w_el * sh_fk[s][1] * k_val;
                fck2 += w_el * sh_fk[s][2] * k_val;
                fck3 += w_el * sh_fk[s][3] * k_val;
            }
            float g_eff = fminf(0.92f, gate_eff * fabsf(r_term) / fmaxf(1.0f, tr_ck));
            fc0 = fmaxf(-3.5f, fminf(3.5f, 0.96f * fc0 + g_eff * (eta_f_eff * eu0 - fck0)));
            fc1 = fmaxf(-3.5f, fminf(3.5f, 0.96f * fc1 + g_eff * (eta_f_eff * eu1 - fck1)));
            fc2 = fmaxf(-3.5f, fminf(3.5f, 0.96f * fc2 + g_eff * (eta_f_eff * eu2 - fck2)));
            fc3 = fmaxf(-3.5f, fminf(3.5f, 0.96f * fc3 + g_eff * (eta_f_eff * eu3 - fck3)));

            if (use_slow && hits == h_steps && d_shufr == nullptr && r_ext_ema > 0.40f && slow_r_ema > 0.35f && slow_r_base > 0.35f) {
                for (int s = k_start; s < h_steps; ++s) {
                    float w_el = powf(elig_gamma, (float)(h_steps - 1 - s));
                    float k_val = sh_kn[s][tid];
                    block_sum4_vals(fc0 * k_val, fc1 * k_val, fc2 * k_val, fc3 * k_val, s_red4, s_fast);
                    if (tid == 0) {
                        #pragma unroll
                        for (int a = 0; a < A_DIM; ++a) {
                            float fv = s_fast[a];
                            float sgn = (fv > 0.0f) ? 1.0f : ((fv < 0.0f) ? -1.0f : 0.0f);
                            float room = fmaxf(0.0f, fminf(2.4f, 2.2f - sgn * sh_slow_phys[s][a])) / 2.4f;
                            s_f2s[a] = fmaxf(-2.0f, fminf(2.0f, fv)) * room;
                        }
                    }
                    __syncthreads();
                    float hdec_s = sh_hdec[s][tid];
                    float scale_f2s = 0.50f * w_el;
                    out_gwah[0 * H_DIM + tid] += scale_f2s * s_f2s[0] * hdec_s;
                    out_gwah[1 * H_DIM + tid] += scale_f2s * s_f2s[1] * hdec_s;
                    out_gwah[2 * H_DIM + tid] += scale_f2s * s_f2s[2] * hdec_s;
                    out_gwah[3 * H_DIM + tid] += scale_f2s * s_f2s[3] * hdec_s;
                    if (tid == 0) {
                        out_gba[0] += scale_f2s * s_f2s[0];
                        out_gba[1] += scale_f2s * s_f2s[1];
                        out_gba[2] += scale_f2s * s_f2s[2];
                        out_gba[3] += scale_f2s * s_f2s[3];
                    }
                    __syncthreads();
                }
            }
        }
        __syncthreads();
    }

    if (use_fast) {
        fc0 *= 0.90f; fc1 *= 0.90f; fc2 *= 0.90f; fc3 *= 0.90f;
    }

    float inv_v = 1.0f / (float)v_n;
    for (int j = 0; j < BLK_SZ; ++j) out_gwloc[tid * BLK_SZ + j] *= inv_v;
    for (int k = 0; k < D_CROSS; ++k) out_gwcross[tid * D_CROSS + k] *= inv_v;
    for (int p = 0; p < P_DIM; ++p) out_guh[tid * P_DIM + p] *= inv_v;
    out_gbh[tid] *= inv_v;
    for (int a = 0; a < A_DIM; ++a) out_gwah[a * H_DIM + tid] *= inv_v;
    if (tid < A_DIM) out_gba[tid] *= inv_v;

    d_h[tid] = h;
    d_hema[tid] = h_ema;
    d_F[0 * H_DIM + tid] = fc0;
    d_F[1 * H_DIM + tid] = fc1;
    d_F[2 * H_DIM + tid] = fc2;
    d_F[3 * H_DIM + tid] = fc3;
    if (tid == 0) {
        d_scalars[0] = r_base;
        d_scalars[1] = slow_r_base;
        d_scalars[2] = r_ext_ema;
        d_scalars[3] = slow_r_ema;
        d_scalars[4] = shock_ema;
        d_scalars[5] = r_fast_base;
        d_rprev[0] = r_ext_prev;
        d_initflag[0] = init_flag;
        out_stats[0] = ep_hits;
        out_stats[1] = ep_slow_r;
        out_stats[2] = ep_ext_sum;
    }
}

extern "C" __global__ void fused_v4_seq_eval_batch(
    const float* __restrict__ d_Wloc,
    const float* __restrict__ d_Wcross,
    const long long* __restrict__ d_idxcross,
    const float* __restrict__ d_Uh,
    const float* __restrict__ d_bh,
    const float* __restrict__ d_Wah,
    const float* __restrict__ d_ba,
    const float* __restrict__ d_tau,
    const int* __restrict__ d_pp,
    const int* __restrict__ d_ap,
    const float* __restrict__ d_xext,
    const long long* __restrict__ d_tgt,
    const int* __restrict__ d_isopp,
    const int* __restrict__ d_gaps,
    const float* __restrict__ d_draws,
    float* __restrict__ out_exact,
    float* __restrict__ out_step0,
    float* __restrict__ out_step1,
    float* __restrict__ out_opp_hits,
    float* __restrict__ out_opp_cnt,
    float* __restrict__ out_kn0,
    int lives,
    int visits,
    int h_steps,
    int s_ticks,
    int delay_ticks,
    float elig_gamma,
    int multi_step,
    int use_meta_plasticity,
    float fixed_gate_f,
    float fixed_eta_f,
    int fast_active,
    int ablate_code
) {
    int life = blockIdx.x;
    if (life >= lives) return;
    int tid = threadIdx.x;
    int mb = tid >> 4;
    int ul = tid & 15;

    __shared__ float s_h[H_DIM];
    __shared__ float sh_kn[MAX_H][H_DIM];
    __shared__ float sh_slow_p[MAX_H][A_DIM];
    __shared__ int sh_alog[MAX_H];
    __shared__ int sh_aphys[MAX_H];

    __shared__ float s_warp[2];
    __shared__ float s_red4[A_DIM][2];
    __shared__ float s_x[P_DIM];
    __shared__ int s_pp[P_DIM];
    __shared__ int s_inv_act[A_DIM];
    __shared__ int s_p19;
    __shared__ float s_slow[A_DIM];
    __shared__ float s_fast[A_DIM];
    __shared__ float s_sp[A_DIM];
    __shared__ float s_eff[A_DIM];
    __shared__ int s_act[3];

    if (tid < P_DIM) {
        int mapped = (d_pp != nullptr) ? d_pp[tid] : tid;
        s_pp[tid] = mapped;
        if (mapped == (P_DIM - 1)) s_p19 = tid;
    }
    if (tid < A_DIM) {
        int am = (d_ap != nullptr) ? d_ap[tid] : tid;
        s_inv_act[am] = tid;
    }
    __syncthreads();

    float wloc[BLK_SZ];
    #pragma unroll
    for (int j = 0; j < BLK_SZ; ++j) {
        wloc[j] = d_Wloc[(mb * BLK_SZ + ul) * BLK_SZ + j];
    }
    float wcross[D_CROSS];
    int ic[D_CROSS];
    #pragma unroll
    for (int k = 0; k < D_CROSS; ++k) {
        wcross[k] = d_Wcross[tid * D_CROSS + k];
        ic[k] = (int)d_idxcross[tid * D_CROSS + k];
    }
    float fc0 = 0.0f, fc1 = 0.0f, fc2 = 0.0f, fc3 = 0.0f;

    float bh_i = d_bh[tid];
    float tau_i = d_tau[tid];
    float om_tau_i = 1.0f - tau_i;
    float uh_p19 = d_Uh[tid * P_DIM + s_p19];
    float h = 0.0f;
    float h_ema = 0.0f;
    float shock_ema = 0.0f;
    float r_ext_prev = 0.0f;

    float exact_sum = 0.0f;
    float step0_sum = 0.0f;
    float step1_sum = 0.0f;
    float opp_hits = 0.0f;
    float opp_cnt = 0.0f;

    for (int v = 0; v < visits; ++v) {
        int lv = life * visits + v;
        int gt = d_gaps[lv];
        float ux_gap = uh_p19 * r_ext_prev;
        for (int tk = 0; tk < gt; ++tk) {
            s_h[tid] = h;
            __syncthreads();
            h = rec_step_from_shared(tid, mb, s_h, wloc, wcross, ic, bh_i + ux_gap, tau_i, om_tau_i, h);
        }

        for (int s = 0; s < h_steps; ++s) {
            if (s > 0) {
                for (int tk = 0; tk < delay_ticks; ++tk) {
                    s_h[tid] = h;
                    __syncthreads();
                    h = rec_step_from_shared(tid, mb, s_h, wloc, wcross, ic, bh_i, tau_i, om_tau_i, h);
                }
                if (ablate_code == 2 || ablate_code == 3) h = 0.0f;
            }

            if (tid < P_DIM) {
                int src_p = s_pp[tid];
                if (src_p < P_EXT) {
                    s_x[tid] = d_xext[(lv * h_steps + s) * P_EXT + src_p];
                } else if (src_p == (P_DIM - 2)) {
                    s_x[tid] = 1.0f;
                } else {
                    s_x[tid] = (s == 0) ? r_ext_prev : 0.0f;
                }
            }
            __syncthreads();
            float ux = 0.0f;
            for (int p = 0; p < P_DIM; ++p) ux += d_Uh[tid * P_DIM + p] * s_x[p];
            for (int tk = 0; tk < s_ticks; ++tk) {
                s_h[tid] = h;
                __syncthreads();
                h = rec_step_from_shared(tid, mb, s_h, wloc, wcross, ic, bh_i + ux, tau_i, om_tau_i, h);
            }

            h_ema = (v == 0 && s == 0) ? h : (0.82f * h_ema + 0.18f * h);
            float kn = dev_relu_key_64(h - h_ema, s_warp);
            sh_kn[s][tid] = kn;
            if (life == 0 && out_kn0 != nullptr) out_kn0[(v * h_steps + s) * H_DIM + tid] = kn;

            block_sum4_to_shared(
                d_Wah[0 * H_DIM + tid] * h,
                d_Wah[1 * H_DIM + tid] * h,
                d_Wah[2 * H_DIM + tid] * h,
                d_Wah[3 * H_DIM + tid] * h,
                s_red4, s_slow, d_ba
            );
            if (fast_active) {
                block_sum4_vals(fc0 * kn, fc1 * kn, fc2 * kn, fc3 * kn, s_red4, s_fast);
            } else if (tid == 0) {
                s_fast[0] = s_fast[1] = s_fast[2] = s_fast[3] = 0.0f;
            }
            __syncthreads();

            sample_action_4_shared(
                s_slow, s_fast, s_inv_act, d_draws[lv * h_steps + s], 0.0f, s_act, s_sp
            );
            if (tid == 0) {
                sh_alog[s] = s_act[0];
                sh_aphys[s] = s_act[1];
                #pragma unroll
                for (int a = 0; a < A_DIM; ++a) sh_slow_p[s][a] = s_sp[a];
            }
            __syncthreads();
        }

        int hits = 0;
        float p_slow_sum = 0.0f;
        for (int s = 0; s < h_steps; ++s) {
            int h_s = (sh_alog[s] == (int)d_tgt[lv * h_steps + s]) ? 1 : 0;
            hits += h_s;
            if (s == 0) step0_sum += (float)h_s;
            else if (s == 1) step1_sum += (float)h_s;
            p_slow_sum += sh_slow_p[s][sh_aphys[s]];
        }
        float exact = (hits == h_steps) ? 1.0f : 0.0f;
        exact_sum += exact;
        float om = (float)d_isopp[lv];
        opp_hits += exact * om;
        opp_cnt += om;

        float miss_frac = (float)(h_steps - hits) / (float)h_steps;
        float r_term = (hits == h_steps) ? 1.0f : -(miss_frac * miss_frac);
        r_ext_prev = r_term;

        float p_slow_ch = p_slow_sum / (float)h_steps;
        float u_v = fminf(1.40f, fmaxf(0.0f, 0.85f - r_term * (2.0f * p_slow_ch - 1.0f)));
        shock_ema = (v == 0) ? u_v : (0.85f * shock_ema + 0.15f * u_v);

        if (fast_active) {
            float gate_eff = use_meta_plasticity
                ? fmaxf(0.70f, fminf(1.65f, 0.70f + 1.40f * fmaxf(0.0f, shock_ema - 0.25f)))
                : fixed_gate_f;
            float eta_f_eff = use_meta_plasticity
                ? fmaxf(0.50f, fminf(3.20f, 0.50f + 4.50f * fmaxf(0.0f, shock_ema - 0.25f)))
                : fixed_eta_f;

            float sgn_r = (r_term > 0.0f) ? 1.0f : ((r_term < 0.0f) ? -1.0f : 0.0f);
            int k_start = multi_step ? 0 : (h_steps - 1);
            float tr_ck = 0.0f;
            float eu0 = 0.0f, eu1 = 0.0f, eu2 = 0.0f, eu3 = 0.0f;
            float fck0 = 0.0f, fck1 = 0.0f, fck2 = 0.0f, fck3 = 0.0f;
            for (int s = k_start; s < h_steps; ++s) {
                float w_el = powf(elig_gamma, (float)(h_steps - 1 - s));
                float k_val = sh_kn[s][tid];
                float kn_n2 = block_sum_64(k_val * k_val, s_warp);
                tr_ck += w_el * kn_n2;
                block_sum4_vals(fc0 * k_val, fc1 * k_val, fc2 * k_val, fc3 * k_val, s_red4, s_fast);
                zero_sum_fast_target_4_shared(sgn_r, sh_aphys[s], sh_slow_p[s], s_eff, 0.02f);
                eu0 += w_el * s_eff[0] * k_val;
                eu1 += w_el * s_eff[1] * k_val;
                eu2 += w_el * s_eff[2] * k_val;
                eu3 += w_el * s_eff[3] * k_val;
                fck0 += w_el * s_fast[0] * k_val;
                fck1 += w_el * s_fast[1] * k_val;
                fck2 += w_el * s_fast[2] * k_val;
                fck3 += w_el * s_fast[3] * k_val;
            }
            float g_eff = fminf(0.92f, gate_eff * fabsf(r_term) / fmaxf(1.0f, tr_ck));
            fc0 = fmaxf(-3.5f, fminf(3.5f, 0.96f * fc0 + g_eff * (eta_f_eff * eu0 - fck0)));
            fc1 = fmaxf(-3.5f, fminf(3.5f, 0.96f * fc1 + g_eff * (eta_f_eff * eu1 - fck1)));
            fc2 = fmaxf(-3.5f, fminf(3.5f, 0.96f * fc2 + g_eff * (eta_f_eff * eu2 - fck2)));
            fc3 = fmaxf(-3.5f, fminf(3.5f, 0.96f * fc3 + g_eff * (eta_f_eff * eu3 - fck3)));
        }
    }

    if (tid == 0) {
        out_exact[life] = exact_sum;
        out_step0[life] = step0_sum;
        out_step1[life] = step1_sum;
        out_opp_hits[life] = opp_hits;
        out_opp_cnt[life] = opp_cnt;
    }
}
"""
    )
    return src.encode("utf-8")


def _get_v4_b3_functions(device: torch.device):
    dev_idx = 0 if device.index is None else int(device.index)
    return get_cached_nvrtc_functions(
        _V4_B3_MODULES,
        (dev_idx, V4_H_DIM, V4_PORTS),
        device,
        _v4_seq_kernel_source,
        b"self_evolving_v4_seq.cu",
        (b"fused_v4_seq_train_block", b"fused_v4_seq_eval_batch"),
    )


def cuda_v4_seq_available(device: torch.device | str | None = None) -> bool:
    """Return True if standalone B3 NVRTC kernels compile and load cleanly."""
    return check_nvrtc_available(device, _get_v4_b3_functions)


class FusedV4SeqRunner(V4FusedRunnerBase):
    """Zero-spill NVRTC runner for Wave B3 compositional sequences train & eval."""

    _EVAL_LIFE_BUFS = ("ev_exact", "ev_step0", "ev_step1", "ev_opp_hits", "ev_opp_cnt")

    def __init__(self, device: torch.device | str = "cuda") -> None:
        super().__init__(device, _get_v4_b3_functions)
        self.out_cov_h_dec = torch.zeros((V4_H_DIM + 1, V4_H_DIM + 1), device=self.device, dtype=torch.float32)
        self.out_stats = torch.zeros((3,), device=self.device, dtype=torch.float32)
        self._init_eval_life_buffers(64, self._EVAL_LIFE_BUFS)
        self._ensure_eval_kn0(256)

    @torch.no_grad()
    def train_block(
        self,
        params: dict[str, torch.Tensor],
        state: dict[str, Any],
        *,
        x_ext: torch.Tensor,
        tgt: torch.Tensor,
        gap_ticks: torch.Tensor,
        draws: torch.Tensor,
        shuf_r: torch.Tensor | None,
        xi: torch.Tensor | None,
        port_perm: torch.Tensor | None = None,
        action_perm: torch.Tensor | None = None,
        s_ticks: int = 2,
        delay_ticks: int = 1,
        sigma_eff: float = 0.16,
        trace_mode: str = "multi_step",
        elig_gamma: float = 0.92,
        use_meta_plasticity: bool = True,
        fixed_gate_f: float = 1.35,
        fixed_eta_f: float = 2.80,
        use_slow: bool = True,
        use_fast: bool = True,
    ) -> dict[str, torch.Tensor]:
        if trace_mode not in ("multi_step", "single_step"):
            raise ValueError(f"Unsupported trace_mode {trace_mode!r}")
        v_n, h_steps = int(tgt.shape[0]), int(tgt.shape[1])
        param_ptrs, perm_ptrs, base_refs = self._pack_base_params(params, port_perm, action_perm)
        refs: list[Any] = [*base_refs]
        state_keys = ("h", "h_ema", "F", "scalars", "r_prev", "init_flag")
        c_args = [
            *param_ptrs,
            *[ctypes.c_uint64(state[k].data_ptr()) for k in state_keys],
            _cptr(x_ext, refs),
            _cptr(tgt, refs, dtype=torch.long),
            _cptr(gap_ticks, refs, dtype=torch.int32),
            _cptr(draws, refs),
            _cptr(shuf_r, refs),
            _cptr(xi, refs),
            *perm_ptrs,
            *self._base_grad_ptrs(),
            ctypes.c_uint64(self.out_cov_h_dec.data_ptr()),
            ctypes.c_uint64(self.out_stats.data_ptr()),
            ctypes.c_int(v_n),
            ctypes.c_int(h_steps),
            ctypes.c_int(int(s_ticks)),
            ctypes.c_int(int(delay_ticks)),
            ctypes.c_float(float(sigma_eff)),
            ctypes.c_float(float(elig_gamma)),
            ctypes.c_int(1 if trace_mode == "multi_step" else 0),
            ctypes.c_int(1 if use_meta_plasticity else 0),
            ctypes.c_float(float(fixed_gate_f)),
            ctypes.c_float(float(fixed_eta_f)),
            ctypes.c_int(1 if use_slow else 0),
            ctypes.c_int(1 if use_fast else 0),
        ]
        _launch(self.backend, self.fn_train, (1, 1, 1), (V4_H_DIM, 1, 1), c_args, self.device)
        return {
            **self._base_grad_outputs(),
            "cov_h_dec": self.out_cov_h_dec,
            "ep_hits": self.out_stats[0],
            "ep_slow_r": self.out_stats[1],
            "ep_ext_r": self.out_stats[2],
        }

    @torch.no_grad()
    def eval_batch(
        self,
        params: dict[str, torch.Tensor],
        *,
        x_ext: torch.Tensor,
        tgt: torch.Tensor,
        is_opp: torch.Tensor,
        gap_ticks: torch.Tensor,
        draws: torch.Tensor,
        port_perm: torch.Tensor | None = None,
        action_perm: torch.Tensor | None = None,
        s_ticks: int = 2,
        delay_ticks: int = 1,
        trace_mode: str = "multi_step",
        elig_gamma: float = 0.92,
        use_meta_plasticity: bool = True,
        fixed_gate_f: float = 1.35,
        fixed_eta_f: float = 2.80,
        use_fast: bool = True,
        ablate: str | None = None,
        ctx_step_id: torch.Tensor | None = None,
    ) -> dict[str, float]:
        if trace_mode not in ("multi_step", "single_step"):
            raise ValueError(f"Unsupported trace_mode {trace_mode!r}")
        if ablate not in (None, "zero_F", "zero_h_step", "zero_F_h_step"):
            raise ValueError(f"Unsupported ablation {ablate!r}")
        lives, visits, h_steps = int(tgt.shape[0]), int(tgt.shape[1]), int(tgt.shape[2])
        self._ensure_eval_life_buffers(lives, self._EVAL_LIFE_BUFS)
        self._ensure_eval_kn0(visits * h_steps)

        param_ptrs, perm_ptrs, base_refs = self._pack_base_params(params, port_perm, action_perm)
        refs: list[Any] = [*base_refs]
        ablate_map = {None: 0, "zero_F": 1, "zero_h_step": 2, "zero_F_h_step": 3}
        ablate_code = ablate_map[ablate]
        fast_active = 1 if (use_fast and ablate not in ("zero_F", "zero_F_h_step")) else 0

        c_args = [
            *param_ptrs,
            *perm_ptrs,
            _cptr(x_ext, refs),
            _cptr(tgt, refs, dtype=torch.long),
            _cptr(is_opp, refs, dtype=torch.int32),
            _cptr(gap_ticks, refs, dtype=torch.int32),
            _cptr(draws, refs),
            ctypes.c_uint64(self.ev_exact.data_ptr()),
            ctypes.c_uint64(self.ev_step0.data_ptr()),
            ctypes.c_uint64(self.ev_step1.data_ptr()),
            ctypes.c_uint64(self.ev_opp_hits.data_ptr()),
            ctypes.c_uint64(self.ev_opp_cnt.data_ptr()),
            ctypes.c_uint64(self.ev_kn0.data_ptr()),
            ctypes.c_int(lives),
            ctypes.c_int(visits),
            ctypes.c_int(h_steps),
            ctypes.c_int(int(s_ticks)),
            ctypes.c_int(int(delay_ticks)),
            ctypes.c_float(float(elig_gamma)),
            ctypes.c_int(1 if trace_mode == "multi_step" else 0),
            ctypes.c_int(1 if use_meta_plasticity else 0),
            ctypes.c_float(float(fixed_gate_f)),
            ctypes.c_float(float(fixed_eta_f)),
            ctypes.c_int(fast_active),
            ctypes.c_int(ablate_code),
        ]
        _launch(self.backend, self.fn_eval, (lives, 1, 1), (V4_H_DIM, 1, 1), c_args, self.device)
        ctx_slice = ctx_step_id[0, 4:visits, :] if (ctx_step_id is not None and int(ctx_step_id.shape[1]) >= visits) else None
        cos_kn = self._compute_eval_cos_kn(4 * h_steps, visits * h_steps, ctx_slice)
        denom = float(lives * visits)
        return {
            "exact_acc": float(self.ev_exact[:lives].sum().item()) / denom,
            "step0_acc": float(self.ev_step0[:lives].sum().item()) / denom,
            "step1_acc": (float(self.ev_step1[:lives].sum().item()) / denom) if h_steps >= 2 else 0.0,
            "opp_acc": float(self.ev_opp_hits[:lives].sum().item()) / max(1.0, float(self.ev_opp_cnt[:lives].sum().item())),
            "cos_kn": cos_kn,
        }


def _v4_unified_kernel_source() -> bytes:
    src = (
        r"""
#define H_DIM 64
#define N_BLK 4
#define BLK_SZ 16
#define D_CROSS 8
#define P_DIM 20
#define P_EXT 18
#define A_DIM 4
#define MAX_H 3
#define EPS_V4 1e-4f
#define LOGIT_CAP 6.0f
#define SLOW_CAP 2.1f
#define V4_GAIN 2.5f

"""
        + V4_CUDA_BLOCK_SUM_64
        + r"""

__device__ __forceinline__ void block_sum4_to_shared(
    float v0, float v1, float v2, float v3,
    float s_red4[A_DIM][2],
    float* s_out4,
    const float* d_ba,
    float* s_raw_out4 = nullptr
) {
    unsigned int mask = 0xFFFFFFFFu;
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        v0 += __shfl_xor_sync(mask, v0, off);
        v1 += __shfl_xor_sync(mask, v1, off);
        v2 += __shfl_xor_sync(mask, v2, off);
        v3 += __shfl_xor_sync(mask, v3, off);
    }
    int tid = threadIdx.x;
    int wid = tid >> 5;
    if ((tid & 31) == 0) {
        s_red4[0][wid] = v0;
        s_red4[1][wid] = v1;
        s_red4[2][wid] = v2;
        s_red4[3][wid] = v3;
    }
    __syncthreads();
    if (tid == 0) {
        #pragma unroll
        for (int a = 0; a < A_DIM; ++a) {
            float rs = s_red4[a][0] + s_red4[a][1] + d_ba[a];
            if (s_raw_out4 != nullptr) s_raw_out4[a] = rs;
            s_out4[a] = SLOW_CAP * tanhf(rs / SLOW_CAP);
        }
    }
    __syncthreads();
}

"""
        + V4_CUDA_BLOCK_SUM4_VALS
        + r"""

__device__ __forceinline__ float dev_relu_key_64(float dv, float* s_warp) {
    float m = block_sum_64(dv, s_warp) * (1.0f / 64.0f);
    float a = fmaxf(0.0f, dv - m);
    float n2 = block_sum_64(a * a, s_warp);
    return a * rsqrtf(n2 + EPS_V4);
}

__device__ __forceinline__ void sample_action_4_shared(
    const float* s_slow,
    const float* s_fast,
    const int* s_inv_act,
    float draw_u,
    float eps_exp,
    int* s_out_log_phys,
    float* s_out_slow_p
) {
    if (threadIdx.x == 0) {
        int i0 = s_inv_act[0], i1 = s_inv_act[1], i2 = s_inv_act[2], i3 = s_inv_act[3];
        float c0 = LOGIT_CAP * tanhf((V4_GAIN * (s_slow[i0] + s_fast[i0])) / LOGIT_CAP);
        float c1 = LOGIT_CAP * tanhf((V4_GAIN * (s_slow[i1] + s_fast[i1])) / LOGIT_CAP);
        float c2 = LOGIT_CAP * tanhf((V4_GAIN * (s_slow[i2] + s_fast[i2])) / LOGIT_CAP);
        float c3 = LOGIT_CAP * tanhf((V4_GAIN * (s_slow[i3] + s_fast[i3])) / LOGIT_CAP);
        float mx = fmaxf(fmaxf(c0, c1), fmaxf(c2, c3));
        float e0 = expf(c0 - mx), e1 = expf(c1 - mx), e2 = expf(c2 - mx), e3 = expf(c3 - mx);
        float inv_e = 1.0f / fmaxf(e0 + e1 + e2 + e3, 1e-8f);
        float p0 = e0 * inv_e, p1 = e1 * inv_e, p2 = e2 * inv_e, p3 = e3 * inv_e;
        if (eps_exp > 0.0f) {
            float keep = 1.0f - eps_exp;
            float u_add = 0.25f * eps_exp;
            p0 = keep * p0 + u_add;
            p1 = keep * p1 + u_add;
            p2 = keep * p2 + u_add;
            p3 = keep * p3 + u_add;
        }
        int act_log = 0;
        float cdf = p0;
        if (draw_u >= cdf) { act_log = 1; }
        cdf += p1;
        if (draw_u >= cdf) { act_log = 2; }
        cdf += p2;
        if (draw_u >= cdf) { act_log = 3; }
        s_out_log_phys[0] = act_log;
        s_out_log_phys[1] = s_inv_act[act_log];

        float sc0 = LOGIT_CAP * tanhf((V4_GAIN * s_slow[0]) / LOGIT_CAP);
        float sc1 = LOGIT_CAP * tanhf((V4_GAIN * s_slow[1]) / LOGIT_CAP);
        float sc2 = LOGIT_CAP * tanhf((V4_GAIN * s_slow[2]) / LOGIT_CAP);
        float sc3 = LOGIT_CAP * tanhf((V4_GAIN * s_slow[3]) / LOGIT_CAP);
        float smx = fmaxf(fmaxf(sc0, sc1), fmaxf(sc2, sc3));
        float se0 = expf(sc0 - smx), se1 = expf(sc1 - smx), se2 = expf(sc2 - smx), se3 = expf(sc3 - smx);
        float sinv = 1.0f / fmaxf(se0 + se1 + se2 + se3, 1e-8f);
        s_out_slow_p[0] = se0 * sinv;
        s_out_slow_p[1] = se1 * sinv;
        s_out_slow_p[2] = se2 * sinv;
        s_out_slow_p[3] = se3 * sinv;

        int slow_act = 0;
        float best_s = s_slow[i0];
        if (s_slow[i1] > best_s) { best_s = s_slow[i1]; slow_act = 1; }
        if (s_slow[i2] > best_s) { best_s = s_slow[i2]; slow_act = 2; }
        if (s_slow[i3] > best_s) { slow_act = 3; }
        s_out_log_phys[2] = slow_act;
    }
    __syncthreads();
}

__device__ __forceinline__ void zero_sum_reinforce_grad_from_p(
    float adv, int phys_act, const float* s_slow_p, const float* s_raw_slow, float* s_m_out
) {
    if (threadIdx.x == 0) {
        float mean_m = 0.0f;
        #pragma unroll
        for (int a = 0; a < A_DIM; ++a) {
            float oh = (a == phys_act) ? 1.0f : 0.0f;
            float p_grad = 0.85f * s_slow_p[a] + 0.0375f;
            float md = 2.0f * adv * (oh - p_grad);
            float sgn = (md > 0.0f) ? 1.0f : ((md < 0.0f) ? -1.0f : 0.0f);
            float sat = fmaxf(0.0f, fminf(2.5f, 2.5f - sgn * s_raw_slow[a])) / 2.5f;
            md *= sat;
            s_m_out[a] = md;
            mean_m += md;
        }
        mean_m *= 0.25f;
        #pragma unroll
        for (int a = 0; a < A_DIM; ++a) s_m_out[a] -= mean_m;
    }
    __syncthreads();
}

__device__ __forceinline__ void zero_sum_fast_target_4_shared(
    float r, int phys_act, const float* s_slow_p, float* s_tgt_out, float neg_mix
) {
    if (threadIdx.x == 0) {
        float other_sum = 0.0f;
        #pragma unroll
        for (int a = 0; a < A_DIM; ++a) {
            if (a != phys_act) other_sum += s_slow_p[a];
        }
        float unif = 1.0f / (float)(A_DIM - 1);
        float neg_active = (r < 0.0f) ? neg_mix : 0.0f;
        if (other_sum > 1e-6f) {
            float inv_os = 1.0f / other_sum;
            #pragma unroll
            for (int a = 0; a < A_DIM; ++a) {
                if (a == phys_act) {
                    s_tgt_out[a] = r;
                } else {
                    float bw = s_slow_p[a] * inv_os;
                    float ow = (neg_active > 0.0f) ? ((1.0f - neg_active) * bw + neg_active * unif) : bw;
                    s_tgt_out[a] = -r * ow;
                }
            }
        } else {
            #pragma unroll
            for (int a = 0; a < A_DIM; ++a) {
                if (a == phys_act) {
                    s_tgt_out[a] = r;
                } else {
                    float bw = (neg_mix > 0.0f) ? unif : 0.0f;
                    float ow = (neg_active > 0.0f) ? ((1.0f - neg_active) * bw + neg_active * unif) : bw;
                    s_tgt_out[a] = -r * ow;
                }
            }
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void acc_covh_tick(
    float h_val, float* s_h, float* out_covh, float* out_covh_dec, int tid
) {
    s_h[tid] = h_val;
    __syncthreads();
    for (int j = 0; j < H_DIM; ++j) {
        float vv = h_val * s_h[j];
        out_covh[tid * (H_DIM + 1) + j] += vv;
        if (out_covh_dec != nullptr) out_covh_dec[tid * (H_DIM + 1) + j] += vv;
    }
    out_covh[tid * (H_DIM + 1) + H_DIM] += h_val;
    if (out_covh_dec != nullptr) out_covh_dec[tid * (H_DIM + 1) + H_DIM] += h_val;
    if (tid == 0) {
        for (int j = 0; j < H_DIM; ++j) {
            float sv = s_h[j];
            out_covh[H_DIM * (H_DIM + 1) + j] += sv;
            if (out_covh_dec != nullptr) out_covh_dec[H_DIM * (H_DIM + 1) + j] += sv;
        }
        out_covh[H_DIM * (H_DIM + 1) + H_DIM] += 1.0f;
        if (out_covh_dec != nullptr) out_covh_dec[H_DIM * (H_DIM + 1) + H_DIM] += 1.0f;
    }
    __syncthreads();
}

__device__ __forceinline__ float rec_step_from_shared(
    int tid, int mb,
    const float* s_h,
    const float* wloc,
    const float* wcross,
    const int* ic,
    float bh_plus_ux_plus_vn,
    float tau_i,
    float om_tau_i,
    float h_prev
) {
    float acc = bh_plus_ux_plus_vn;
    int base_b = mb * BLK_SZ;
    #pragma unroll
    for (int j = 0; j < BLK_SZ; ++j) acc += wloc[j] * s_h[base_b + j];
    #pragma unroll
    for (int k = 0; k < D_CROSS; ++k) acc += wcross[k] * s_h[ic[k]];
    float res = om_tau_i * h_prev + tau_i * tanhf(acc);
    __syncthreads();
    return res;
}

extern "C" __global__ void fused_v4_unified_train_block(
    const float* __restrict__ d_Wloc,
    const float* __restrict__ d_Wcross,
    const long long* __restrict__ d_idxcross,
    const float* __restrict__ d_Uh,
    const float* __restrict__ d_bh,
    const float* __restrict__ d_Wah,
    const float* __restrict__ d_ba,
    const float* __restrict__ d_tau,
    float* __restrict__ d_h,
    float* __restrict__ d_hema,
    float* __restrict__ d_F,
    float* __restrict__ d_Wpred,
    float* __restrict__ d_meanx,
    float* __restrict__ d_meany,
    float* __restrict__ d_mseslow,
    float* __restrict__ d_msefast,
    float* __restrict__ d_cnta,
    float* __restrict__ d_scalars,
    float* __restrict__ d_rprev,
    int* __restrict__ d_initflag,
    const float* __restrict__ d_xstep0,
    const float* __restrict__ d_xstep1cond,
    const float* __restrict__ d_xstep2,
    const float* __restrict__ d_r0cond,
    const long long* __restrict__ d_tgt0,
    const long long* __restrict__ d_tgt1cond,
    const float* __restrict__ d_r1scalecond,
    const long long* __restrict__ d_tgt2,
    const int* __restrict__ d_gaps,
    const float* __restrict__ d_draws,
    const float* __restrict__ d_shufr,
    const float* __restrict__ d_xi,
    const int* __restrict__ d_pp,
    const int* __restrict__ d_ap,
    float* __restrict__ out_gwloc,
    float* __restrict__ out_gwcross,
    float* __restrict__ out_guh,
    float* __restrict__ out_gbh,
    float* __restrict__ out_gwah,
    float* __restrict__ out_gba,
    float* __restrict__ out_covx,
    float* __restrict__ out_covh,
    float* __restrict__ out_covh_dec,
    float* __restrict__ out_stats,
    int v_n,
    int h_steps,
    int s_ticks,
    int delay_ticks,
    float sigma_eff,
    float elig_gamma,
    float lp_beta,
    float fixed_gate_f,
    float fixed_eta_f,
    int curiosity_code,
    int multi_step,
    int use_meta_plasticity,
    int use_slow,
    int use_fast
) {
    int tid = threadIdx.x;
    int mb = tid >> 4;
    int ul = tid & 15;

    __shared__ float s_h[H_DIM];
    __shared__ float sh_hsum[MAX_H][H_DIM];
    __shared__ float sh_hdec[MAX_H][H_DIM];
    __shared__ float sh_vn[MAX_H][H_DIM];
    __shared__ float sh_kn[MAX_H][H_DIM];
    __shared__ float sh_x[MAX_H][P_DIM];
    __shared__ float sh_dx[P_DIM];
    __shared__ float sh_fk[MAX_H][A_DIM];
    __shared__ float sh_slow_phys[MAX_H][A_DIM];
    __shared__ float sh_slow_p[MAX_H][A_DIM];
    __shared__ int sh_alog[MAX_H];
    __shared__ int sh_aphys[MAX_H];
    __shared__ int sh_slowact[MAX_H];

    // Shared scalar state to minimize live registers and avoid local spill
    // [0:r_base, 1:slow_r_base, 2:r_ext_ema, 3:slow_r_ema, 4:shock_ema, 5:r_cur_base,
    //  6:r_ext_prev, 7:bonus_lp, 8:adv_tot, 9:adv_slow, 10:adv_cur, 11:r_term,
    //  12:ep_hits, 13:ep_slow_r, 14:ep_ext_sum, 15:ep_probe, 16:ep_tv, 17:gate_eff, 18:eta_f_eff, 19:sc_base]
    __shared__ float s_st[21];
    __shared__ int s_ist[2];  // [0:init_flag, 1:cur_init_flag]

    __shared__ float s_warp[2];
    __shared__ float s_red4[A_DIM][2];
    __shared__ float s_sc[4];
    __shared__ int s_pp[P_DIM];
    __shared__ int s_inv_act[A_DIM];
    __shared__ int s_p19;
    __shared__ float s_slow[A_DIM];
    __shared__ float s_raw_slow[A_DIM];
    __shared__ float s_fast[A_DIM];
    __shared__ float s_sp[A_DIM];
    __shared__ float s_m[A_DIM];
    __shared__ float s_eff[A_DIM];
    __shared__ float s_f2s[A_DIM];
    __shared__ int s_act[3];

    if (tid < P_DIM) {
        int mapped = (d_pp != nullptr) ? d_pp[tid] : tid;
        s_pp[tid] = mapped;
        if (mapped == (P_DIM - 1)) s_p19 = tid;
        for (int j = 0; j < P_DIM; ++j) out_covx[tid * P_DIM + j] = 0.0f;
    }
    if (tid < A_DIM) {
        int a_mapped = (d_ap != nullptr) ? d_ap[tid] : tid;
        s_inv_act[a_mapped] = tid;
        out_gba[tid] = 0.0f;
    }
    for (int j = 0; j < BLK_SZ; ++j) out_gwloc[tid * BLK_SZ + j] = 0.0f;
    for (int k = 0; k < D_CROSS; ++k) out_gwcross[tid * D_CROSS + k] = 0.0f;
    for (int p = 0; p < P_DIM; ++p) out_guh[tid * P_DIM + p] = 0.0f;
    out_gbh[tid] = 0.0f;
    for (int a = 0; a < A_DIM; ++a) out_gwah[a * H_DIM + tid] = 0.0f;
    for (int j = 0; j <= H_DIM; ++j) {
        out_covh[tid * (H_DIM + 1) + j] = 0.0f;
        out_covh_dec[tid * (H_DIM + 1) + j] = 0.0f;
    }
    if (tid == 0) {
        for (int j = 0; j <= H_DIM; ++j) {
            out_covh[H_DIM * (H_DIM + 1) + j] = 0.0f;
            out_covh_dec[H_DIM * (H_DIM + 1) + j] = 0.0f;
        }
        s_st[0] = d_scalars[0];
        s_st[1] = d_scalars[1];
        s_st[2] = d_scalars[2];
        s_st[3] = d_scalars[3];
        s_st[4] = d_scalars[4];
        s_st[5] = d_scalars[5];
        s_st[6] = d_rprev[0];
        s_st[7] = 0.0f;
        s_st[12] = 0.0f;
        s_st[13] = 0.0f;
        s_st[14] = 0.0f;
        s_st[15] = 0.0f;
        s_st[16] = 0.0f;
        s_ist[0] = d_initflag[0];
        s_ist[1] = (d_scalars[6] >= 0.5f) ? 1 : 0;
    }
    __syncthreads();

    float wloc[BLK_SZ];
    #pragma unroll
    for (int j = 0; j < BLK_SZ; ++j) {
        wloc[j] = d_Wloc[(mb * BLK_SZ + ul) * BLK_SZ + j];
    }
    float wcross[D_CROSS];
    int ic[D_CROSS];
    #pragma unroll
    for (int k = 0; k < D_CROSS; ++k) {
        wcross[k] = d_Wcross[tid * D_CROSS + k];
        ic[k] = (int)d_idxcross[tid * D_CROSS + k];
    }
    float fc0 = d_F[0 * H_DIM + tid];
    float fc1 = d_F[1 * H_DIM + tid];
    float fc2 = d_F[2 * H_DIM + tid];
    float fc3 = d_F[3 * H_DIM + tid];

    float bh_i = d_bh[tid];
    float tau_i = d_tau[tid];
    float om_tau_i = 1.0f - tau_i;
    float h = d_h[tid];
    float h_ema = d_hema[tid];
    float uh_p19 = d_Uh[tid * P_DIM + s_p19];

    for (int v = 0; v < v_n; ++v) {
        int gt = d_gaps[v];
        float r_prev_now = s_st[6];
        float ux_gap = (fabsf(r_prev_now) > 0.0f) ? (uh_p19 * r_prev_now) : 0.0f;
        for (int tk = 0; tk < gt; ++tk) {
            s_h[tid] = h;
            __syncthreads();
            h = rec_step_from_shared(tid, mb, s_h, wloc, wcross, ic, bh_i + ux_gap, tau_i, om_tau_i, h);
        }

        if (tid == 0) s_st[7] = 0.0f;
        __syncthreads();
        float eps_exp = (s_st[4] > 0.40f) ? 0.06f : 0.0f;

        for (int s = 0; s < h_steps; ++s) {
            if (s > 0) {
                float vn_prev = sh_vn[s - 1][tid];
                float hd_prev = 0.0f;
                for (int tk = 0; tk < delay_ticks; ++tk) {
                    float hp = h;
                    hd_prev += hp;
                    acc_covh_tick(hp, s_h, out_covh, nullptr, tid);
                    h = rec_step_from_shared(tid, mb, s_h, wloc, wcross, ic, bh_i + vn_prev, tau_i, om_tau_i, hp);
                }
                sh_hsum[s - 1][tid] += hd_prev;
                __syncthreads();
            }

            if (tid < P_DIM) {
                int src_p = s_pp[tid];
                float xv = 0.0f;
                if (src_p < P_EXT) {
                    if (s == 0) {
                        xv = d_xstep0[v * P_EXT + src_p];
                    } else if (s == 1) {
                        xv = d_xstep1cond[(v * A_DIM + sh_alog[0]) * P_EXT + src_p];
                    } else {
                        xv = d_xstep2[v * P_EXT + src_p];
                    }
                } else if (src_p == (P_DIM - 2)) {
                    xv = 1.0f;
                } else {
                    xv = (s == 0) ? r_prev_now : 0.0f;
                }
                sh_x[s][tid] = xv;
            }
            __syncthreads();

            if (s == 1) {
                int a0p = sh_aphys[0];
                float c_now = d_cnta[a0p];
                if (c_now < 0.5f) {
                    if (tid < P_DIM) {
                        int off1 = a0p * P_DIM + tid;
                        d_meanx[off1] = sh_x[0][tid];
                        d_meany[off1] = sh_x[1][tid];
                    }
                    if (tid == 0) {
                        d_mseslow[a0p] = 0.0f;
                        d_msefast[a0p] = 0.0f;
                        d_cnta[a0p] = 1.0f;
                        s_st[7] = 0.0f;
                    }
                    __syncthreads();
                } else {
                    float mx_t = 0.0f, my_t = 0.0f, dx_t = 0.0f, dy_t = 0.0f;
                    if (tid < P_DIM) {
                        int off1 = a0p * P_DIM + tid;
                        mx_t = d_meanx[off1];
                        my_t = d_meany[off1];
                        dx_t = sh_x[0][tid] - mx_t;
                        dy_t = sh_x[1][tid] - my_t;
                        sh_dx[tid] = dx_t;
                    }
                    __syncthreads();
                    float err_t = 0.0f, err_sq_t = 0.0f, dx_sq_t = 0.0f;
                    if (tid < P_DIM) {
                        float pred_t = 0.0f;
                        int base_w = a0p * P_DIM * P_DIM + tid * P_DIM;
                        for (int j = 0; j < P_DIM; ++j) pred_t += d_Wpred[base_w + j] * sh_dx[j];
                        err_t = dy_t - pred_t;
                        err_sq_t = err_t * err_t;
                        dx_sq_t = dx_t * dx_t;
                    }
                    block_sum4_vals(err_sq_t, dx_sq_t, 0.0f, 0.0f, s_red4, s_sc);
                    if (tid == 0) {
                        float err_sq = s_sc[0];
                        float dx_sq = s_sc[1];
                        float ms_old = d_mseslow[a0p];
                        float mf_old = d_msefast[a0p];
                        float b_lp = 0.0f;
                        if (ms_old <= 0.0f) {
                            if (err_sq > 0.05f) {
                                d_mseslow[a0p] = err_sq;
                                d_msefast[a0p] = err_sq;
                            }
                        } else {
                            float ms_new = 0.92f * ms_old + 0.08f * err_sq;
                            float mf_new = 0.72f * mf_old + 0.28f * err_sq;
                            d_mseslow[a0p] = ms_new;
                            d_msefast[a0p] = mf_new;
                            if (curiosity_code == 1) {
                                b_lp = fminf(1.0f, fmaxf(0.0f, (ms_new - mf_new) / (ms_new + 0.5f) - 0.18f));
                            } else if (curiosity_code == 2) {
                                b_lp = fminf(1.0f, fmaxf(0.0f, err_sq / 6.0f));
                            }
                        }
                        s_st[7] = b_lp;
                        s_sc[2] = 0.60f / (dx_sq + 0.5f);
                        s_sc[3] = 1.0f / fminf(c_now + 1.0f, 20.0f);
                        d_cnta[a0p] = c_now + 1.0f;
                    }
                    __syncthreads();
                    if (tid < P_DIM) {
                        float alpha_p = s_sc[2];
                        float alpha_m = s_sc[3];
                        int base_w = a0p * P_DIM * P_DIM + tid * P_DIM;
                        for (int j = 0; j < P_DIM; ++j) {
                            d_Wpred[base_w + j] = 0.99f * d_Wpred[base_w + j] + alpha_p * err_t * sh_dx[j];
                        }
                        int off1 = a0p * P_DIM + tid;
                        d_meanx[off1] = mx_t + alpha_m * dx_t;
                        d_meany[off1] = my_t + alpha_m * dy_t;
                    }
                    __syncthreads();
                }
            }

            if (tid < P_DIM) {
                float xsv = (float)s_ticks * sh_x[s][tid];
                for (int j = 0; j < P_DIM; ++j) out_covx[tid * P_DIM + j] += xsv * sh_x[s][j];
            }
            float ux = 0.0f;
            for (int p = 0; p < P_DIM; ++p) ux += d_Uh[tid * P_DIM + p] * sh_x[s][p];

            float vn = (use_slow && sigma_eff > 1e-4f && d_xi != nullptr)
                ? d_xi[(v * h_steps + s) * H_DIM + tid]
                : 0.0f;
            sh_vn[s][tid] = vn;

            float h_sum = 0.0f;
            for (int tk = 0; tk < s_ticks; ++tk) {
                float hp = h;
                h_sum += hp;
                acc_covh_tick(hp, s_h, out_covh, nullptr, tid);
                h = rec_step_from_shared(tid, mb, s_h, wloc, wcross, ic, bh_i + ux + vn, tau_i, om_tau_i, hp);
            }
            float h_dec = h;
            acc_covh_tick(h_dec, s_h, out_covh, out_covh_dec, tid);
            sh_hsum[s][tid] = h_sum;
            sh_hdec[s][tid] = h_dec;

            h_ema = (s_ist[0] == 0 && s == 0) ? h_dec : (0.82f * h_ema + 0.18f * h_dec);
            float kn = dev_relu_key_64(h_dec - h_ema, s_warp);
            sh_kn[s][tid] = kn;

            block_sum4_to_shared(
                d_Wah[0 * H_DIM + tid] * h_dec,
                d_Wah[1 * H_DIM + tid] * h_dec,
                d_Wah[2 * H_DIM + tid] * h_dec,
                d_Wah[3 * H_DIM + tid] * h_dec,
                s_red4, s_slow, d_ba, s_raw_slow
            );
            if (use_fast) {
                block_sum4_vals(fc0 * kn, fc1 * kn, fc2 * kn, fc3 * kn, s_red4, s_fast);
            } else if (tid == 0) {
                s_fast[0] = s_fast[1] = s_fast[2] = s_fast[3] = 0.0f;
            }
            __syncthreads();

            sample_action_4_shared(
                s_slow, s_fast, s_inv_act, d_draws[v * h_steps + s], eps_exp, s_act, s_sp
            );
            if (tid == 0) {
                sh_alog[s] = s_act[0];
                sh_aphys[s] = s_act[1];
                sh_slowact[s] = s_act[2];
                #pragma unroll
                for (int a = 0; a < A_DIM; ++a) {
                    sh_fk[s][a] = s_fast[a];
                    sh_slow_phys[s][a] = s_raw_slow[a];
                    sh_slow_p[s][a] = s_sp[a];
                }
            }
            __syncthreads();
        }

        if (tid == 0) {
            if (h_steps >= 2) {
                if (sh_alog[0] == 2) s_st[15] += 1.0f;
                else if (sh_alog[0] == 3) s_st[16] += 1.0f;
            }
            int t0_v = (int)d_tgt0[v];
            float exact = 0.0f;
            float r0_ext = 0.0f;
            float r_lin = 0.0f;
            float r_term = 0.0f;
            if (t0_v < 0) {
                int a0_l = sh_alog[0];
                int t1_v = (int)d_tgt1cond[v * A_DIM + a0_l];
                float sc1 = d_r1scalecond[v * A_DIM + a0_l];
                int hit1 = (t1_v >= 0 && sh_alog[1] == t1_v) ? 1 : 0;
                exact = (a0_l == 2 && hit1 == 1) ? 1.0f : 0.0f;
                r0_ext = (d_shufr != nullptr) ? 0.0f : d_r0cond[v * A_DIM + a0_l];
                if (d_shufr != nullptr) {
                    r_lin = d_shufr[v];
                    r_term = d_shufr[v];
                } else if (t1_v >= 0) {
                    r_lin = sc1 * (2.0f * (float)hit1 - 1.0f);
                    r_term = r_lin;
                }
            } else {
                int hits = (sh_alog[0] == t0_v) ? 1 : 0;
                if (h_steps >= 2 && sh_alog[1] == (int)d_tgt1cond[v * A_DIM + sh_alog[0]]) hits += 1;
                if (h_steps >= 3 && sh_alog[2] == (int)d_tgt2[v]) hits += 1;
                exact = (hits == h_steps) ? 1.0f : 0.0f;
                if (d_shufr != nullptr) {
                    r_lin = d_shufr[v];
                    r_term = d_shufr[v];
                } else {
                    float frac = (float)hits / (float)h_steps;
                    float miss_frac = (float)(h_steps - hits) / (float)h_steps;
                    r_lin = 2.0f * frac - 1.0f;
                    r_term = (hits == h_steps) ? 1.0f : -(miss_frac * miss_frac);
                }
            }
            s_st[12] += exact;
            s_st[14] += r_term;
            s_st[11] = r_term;

            int match_cnt = 0;
            float p_slow_sum = 0.0f;
            for (int s = 0; s < h_steps; ++s) {
                if (sh_slowact[s] == sh_alog[s]) match_cnt += 1;
                p_slow_sum += sh_slow_p[s][sh_aphys[s]];
            }
            float r_slow;
            if (match_cnt == h_steps) {
                r_slow = r_term;
            } else if (r_term > 0.0f) {
                r_slow = -r_term * (1.0f - 2.0f * ((float)match_cnt / (float)h_steps));
            } else {
                r_slow = r_term * ((float)match_cnt / (float)h_steps);
            }
            s_st[13] += r_slow;

            float adv_tot = r_lin - s_st[0];
            float adv_slow = r_slow - s_st[1];
            s_st[8] = adv_tot;
            s_st[9] = adv_slow;
            s_st[0] = 0.94f * s_st[0] + 0.06f * r_lin;
            s_st[1] = 0.94f * s_st[1] + 0.06f * r_slow;
            s_st[2] = 0.96f * s_st[2] + 0.04f * r_term;
            s_st[3] = 0.975f * s_st[3] + 0.025f * r_slow;
            s_st[6] = r_term;

            float m_sig_0 = 0.0f;
            if (h_steps >= 2) {
                int delay_credit_0 = (multi_step || (0 == h_steps - 1)) ? 1 : 0;
                float r_s0_tot = (delay_credit_0 ? (powf(elig_gamma, (float)(h_steps - 1)) * r_lin) : 0.0f)
                    + r0_ext
                    + ((curiosity_code != 0 && d_shufr == nullptr) ? (lp_beta * s_st[7]) : 0.0f);
                if (s_ist[1] == 0) {
                    s_st[5] = r_s0_tot;
                    s_ist[1] = 1;
                }
                m_sig_0 = r_s0_tot - s_st[5];
                s_st[5] = 0.92f * s_st[5] + 0.08f * r_s0_tot;
            }
            s_st[10] = m_sig_0;
            s_st[20] = (h_steps >= 2) ? (r_term + r0_ext) : r_term;

            float p_slow_chain = p_slow_sum / (float)h_steps;
            float u_v = fminf(1.40f, fmaxf(0.0f, 0.85f - r_term * (2.0f * p_slow_chain - 1.0f)));
            s_st[4] = (s_ist[0] == 0) ? u_v : (0.85f * s_st[4] + 0.15f * u_v);
            if (s_ist[0] == 0) s_ist[0] = 1;

            s_st[17] = use_meta_plasticity
                ? fmaxf(0.70f, fminf(1.65f, 0.70f + 1.40f * fmaxf(0.0f, s_st[4] - 0.25f)))
                : fixed_gate_f;
            s_st[18] = use_meta_plasticity
                ? fmaxf(0.50f, fminf(3.20f, 0.50f + 4.50f * fmaxf(0.0f, s_st[4] - 0.25f)))
                : fixed_eta_f;
            float inv_sig = (sigma_eff > 1e-4f) ? (1.0f / (2.5f * sigma_eff * sigma_eff)) : 0.0f;
            s_st[19] = (0.5f * adv_tot + 0.5f * adv_slow) * inv_sig;
        }
        __syncthreads();

        int k_start = multi_step ? 0 : (h_steps - 1);
        if (use_slow) {
            float sc_base = s_st[19];
            float adv_tot = s_st[8];
            float m_sig_0 = s_st[10];
            for (int s = 0; s < h_steps; ++s) {
                int delay_credit = (multi_step || (s == h_steps - 1)) ? 1 : 0;
                float w_el = powf(elig_gamma, (float)(h_steps - 1 - s));
                if (delay_credit && sigma_eff > 1e-4f) {
                    float c_v = sh_vn[s][tid] * (w_el * sc_base);
                    int base_b = mb * BLK_SZ;
                    for (int j = 0; j < BLK_SZ; ++j) {
                        out_gwloc[tid * BLK_SZ + j] += c_v * sh_hsum[s][base_b + j];
                    }
                    for (int k = 0; k < D_CROSS; ++k) {
                        out_gwcross[tid * D_CROSS + k] += c_v * sh_hsum[s][ic[k]];
                    }
                    for (int p = 0; p < P_DIM; ++p) {
                        out_guh[tid * P_DIM + p] += c_v * ((float)s_ticks * sh_x[s][p]);
                    }
                    int extra_d = (s < h_steps - 1) ? delay_ticks : 0;
                    out_gbh[tid] += c_v * (float)(s_ticks + extra_d);
                }
                int do_motor = (delay_credit || (s == 0 && h_steps >= 2)) ? 1 : 0;
                if (do_motor) {
                    float m_sig_s = (s == 0 && h_steps >= 2) ? m_sig_0 : (w_el * adv_tot);
                    zero_sum_reinforce_grad_from_p(m_sig_s, sh_aphys[s], sh_slow_p[s], sh_slow_phys[s], s_m);
                    float hdec_s = sh_hdec[s][tid];
                    out_gwah[0 * H_DIM + tid] += s_m[0] * hdec_s;
                    out_gwah[1 * H_DIM + tid] += s_m[1] * hdec_s;
                    out_gwah[2 * H_DIM + tid] += s_m[2] * hdec_s;
                    out_gwah[3 * H_DIM + tid] += s_m[3] * hdec_s;
                    if (tid == 0) {
                        out_gba[0] += s_m[0];
                        out_gba[1] += s_m[1];
                        out_gba[2] += s_m[2];
                        out_gba[3] += s_m[3];
                    }
                    __syncthreads();
                }
            }
        }

        if (use_fast) {
            float r_term = s_st[11];
            float r_f0 = s_st[20];
            float gate_eff = s_st[17];
            float eta_f_eff = s_st[18];
            float g_amp = (h_steps >= 2) ? fmaxf(fabsf(r_term), fabsf(r_f0)) : fabsf(r_term);
            float tr_ck = 0.0f;
            float eu0 = 0.0f, eu1 = 0.0f, eu2 = 0.0f, eu3 = 0.0f;
            float fck0 = 0.0f, fck1 = 0.0f, fck2 = 0.0f, fck3 = 0.0f;
            for (int s = k_start; s < h_steps; ++s) {
                float w_el = powf(elig_gamma, (float)(h_steps - 1 - s));
                float k_val = sh_kn[s][tid];
                float kn_n2 = block_sum_64(k_val * k_val, s_warp);
                tr_ck += w_el * kn_n2;
                float r_fs = (s == 0 && h_steps >= 2) ? r_f0 : r_term;
                float sgn_fs = (r_fs > 0.0f) ? 1.0f : ((r_fs < 0.0f) ? -1.0f : 0.0f);
                float scale_fs = (g_amp > 1e-6f) ? (fabsf(r_fs) / g_amp) : 0.0f;
                zero_sum_fast_target_4_shared(sgn_fs, sh_aphys[s], sh_slow_p[s], s_eff, 0.05f);
                eu0 += w_el * (s_eff[0] * scale_fs) * k_val;
                eu1 += w_el * (s_eff[1] * scale_fs) * k_val;
                eu2 += w_el * (s_eff[2] * scale_fs) * k_val;
                eu3 += w_el * (s_eff[3] * scale_fs) * k_val;
                fck0 += w_el * sh_fk[s][0] * k_val;
                fck1 += w_el * sh_fk[s][1] * k_val;
                fck2 += w_el * sh_fk[s][2] * k_val;
                fck3 += w_el * sh_fk[s][3] * k_val;
            }
            float g_eff = fminf(0.92f, gate_eff * g_amp / fmaxf(1.0f, tr_ck));
            fc0 = fmaxf(-3.5f, fminf(3.5f, 0.96f * fc0 + g_eff * (eta_f_eff * eu0 - fck0)));
            fc1 = fmaxf(-3.5f, fminf(3.5f, 0.96f * fc1 + g_eff * (eta_f_eff * eu1 - fck1)));
            fc2 = fmaxf(-3.5f, fminf(3.5f, 0.96f * fc2 + g_eff * (eta_f_eff * eu2 - fck2)));
            fc3 = fmaxf(-3.5f, fminf(3.5f, 0.96f * fc3 + g_eff * (eta_f_eff * eu3 - fck3)));

            if (use_slow && r_term > 0.50f && d_shufr == nullptr && s_st[2] > 0.45f && s_st[3] > 0.40f && s_st[1] > 0.40f) {
                for (int s = k_start; s < h_steps; ++s) {
                    float w_el = powf(elig_gamma, (float)(h_steps - 1 - s));
                    float k_val = sh_kn[s][tid];
                    block_sum4_vals(fc0 * k_val, fc1 * k_val, fc2 * k_val, fc3 * k_val, s_red4, s_fast);
                    if (tid == 0) {
                        #pragma unroll
                        for (int a = 0; a < A_DIM; ++a) {
                            float fv = s_fast[a];
                            float sgn = (fv > 0.0f) ? 1.0f : ((fv < 0.0f) ? -1.0f : 0.0f);
                            float room = fmaxf(0.0f, fminf(2.4f, 2.2f - sgn * sh_slow_phys[s][a])) / 2.4f;
                            s_f2s[a] = fmaxf(-2.0f, fminf(2.0f, fv)) * room;
                        }
                    }
                    __syncthreads();
                    float hdec_s = sh_hdec[s][tid];
                    float scale_f2s = 0.50f * w_el;
                    out_gwah[0 * H_DIM + tid] += scale_f2s * s_f2s[0] * hdec_s;
                    out_gwah[1 * H_DIM + tid] += scale_f2s * s_f2s[1] * hdec_s;
                    out_gwah[2 * H_DIM + tid] += scale_f2s * s_f2s[2] * hdec_s;
                    out_gwah[3 * H_DIM + tid] += scale_f2s * s_f2s[3] * hdec_s;
                    if (tid == 0) {
                        out_gba[0] += scale_f2s * s_f2s[0];
                        out_gba[1] += scale_f2s * s_f2s[1];
                        out_gba[2] += scale_f2s * s_f2s[2];
                        out_gba[3] += scale_f2s * s_f2s[3];
                    }
                    __syncthreads();
                }
            }
        }
        __syncthreads();
    }

    if (use_fast) {
        fc0 *= 0.90f; fc1 *= 0.90f; fc2 *= 0.90f; fc3 *= 0.90f;
    }

    float inv_v = 1.0f / (float)v_n;
    for (int j = 0; j < BLK_SZ; ++j) out_gwloc[tid * BLK_SZ + j] *= inv_v;
    for (int k = 0; k < D_CROSS; ++k) out_gwcross[tid * D_CROSS + k] *= inv_v;
    for (int p = 0; p < P_DIM; ++p) out_guh[tid * P_DIM + p] *= inv_v;
    out_gbh[tid] *= inv_v;
    for (int a = 0; a < A_DIM; ++a) out_gwah[a * H_DIM + tid] *= inv_v;
    if (tid < A_DIM) out_gba[tid] *= inv_v;

    d_h[tid] = h;
    d_hema[tid] = h_ema;
    d_F[0 * H_DIM + tid] = fc0;
    d_F[1 * H_DIM + tid] = fc1;
    d_F[2 * H_DIM + tid] = fc2;
    d_F[3 * H_DIM + tid] = fc3;
    if (tid == 0) {
        d_scalars[0] = s_st[0];
        d_scalars[1] = s_st[1];
        d_scalars[2] = s_st[2];
        d_scalars[3] = s_st[3];
        d_scalars[4] = s_st[4];
        d_scalars[5] = s_st[5];
        d_scalars[6] = (float)s_ist[1];
        d_rprev[0] = s_st[6];
        d_initflag[0] = s_ist[0];
        out_stats[0] = s_st[12];
        out_stats[1] = s_st[13];
        out_stats[2] = s_st[14];
        out_stats[3] = s_st[15];
        out_stats[4] = s_st[16];
    }
}

extern "C" __global__ void fused_v4_unified_eval_batch(
    const float* __restrict__ d_Wloc,
    const float* __restrict__ d_Wcross,
    const long long* __restrict__ d_idxcross,
    const float* __restrict__ d_Uh,
    const float* __restrict__ d_bh,
    const float* __restrict__ d_Wah,
    const float* __restrict__ d_ba,
    const float* __restrict__ d_tau,
    const int* __restrict__ d_pp,
    const int* __restrict__ d_ap,
    const float* __restrict__ d_xstep0,
    const float* __restrict__ d_xstep1cond,
    const float* __restrict__ d_xstep2,
    const long long* __restrict__ d_tgt0,
    const long long* __restrict__ d_tgt1cond,
    const float* __restrict__ d_r1scalecond,
    const long long* __restrict__ d_tgt2,
    const int* __restrict__ d_isopp,
    const int* __restrict__ d_gaps,
    const float* __restrict__ d_draws,
    float* __restrict__ out_exact,
    float* __restrict__ out_step0,
    float* __restrict__ out_step1,
    float* __restrict__ out_opp_hits,
    float* __restrict__ out_opp_cnt,
    float* __restrict__ out_probe_cnt,
    float* __restrict__ out_tv_cnt,
    float* __restrict__ out_kn0,
    int lives,
    int visits,
    int h_steps,
    int s_ticks,
    int delay_ticks,
    float elig_gamma,
    int multi_step,
    int use_meta_plasticity,
    float fixed_gate_f,
    float fixed_eta_f,
    int fast_active,
    int ablate_code
) {
    int life = blockIdx.x;
    if (life >= lives) return;
    int tid = threadIdx.x;
    int mb = tid >> 4;
    int ul = tid & 15;

    __shared__ float s_h[H_DIM];
    __shared__ float sh_kn[MAX_H][H_DIM];
    __shared__ float sh_slow_p[MAX_H][A_DIM];
    __shared__ int sh_alog[MAX_H];
    __shared__ int sh_aphys[MAX_H];

    // [0:exact_sum, 1:step0_sum, 2:step1_sum, 3:opp_hits, 4:opp_cnt, 5:probe_cnt, 6:tv_cnt, 7:r_term]
    __shared__ float s_ev[8];
    __shared__ float s_warp[2];
    __shared__ float s_red4[A_DIM][2];
    __shared__ float s_x[P_DIM];
    __shared__ int s_pp[P_DIM];
    __shared__ int s_inv_act[A_DIM];
    __shared__ int s_p19;
    __shared__ float s_slow[A_DIM];
    __shared__ float s_raw_slow[A_DIM];
    __shared__ float s_fast[A_DIM];
    __shared__ float s_sp[A_DIM];
    __shared__ float s_eff[A_DIM];
    __shared__ int s_act[3];

    if (tid < P_DIM) {
        int mapped = (d_pp != nullptr) ? d_pp[tid] : tid;
        s_pp[tid] = mapped;
        if (mapped == (P_DIM - 1)) s_p19 = tid;
    }
    if (tid < A_DIM) {
        int am = (d_ap != nullptr) ? d_ap[tid] : tid;
        s_inv_act[am] = tid;
    }
    if (tid == 0) {
        for (int k = 0; k < 8; ++k) s_ev[k] = 0.0f;
    }
    __syncthreads();

    float wloc[BLK_SZ];
    #pragma unroll
    for (int j = 0; j < BLK_SZ; ++j) {
        wloc[j] = d_Wloc[(mb * BLK_SZ + ul) * BLK_SZ + j];
    }
    float wcross[D_CROSS];
    int ic[D_CROSS];
    #pragma unroll
    for (int k = 0; k < D_CROSS; ++k) {
        wcross[k] = d_Wcross[tid * D_CROSS + k];
        ic[k] = (int)d_idxcross[tid * D_CROSS + k];
    }
    float fc0 = 0.0f, fc1 = 0.0f, fc2 = 0.0f, fc3 = 0.0f;

    float bh_i = d_bh[tid];
    float tau_i = d_tau[tid];
    float om_tau_i = 1.0f - tau_i;
    float uh_p19 = d_Uh[tid * P_DIM + s_p19];
    float h = 0.0f;
    float h_ema = 0.0f;
    float shock_ema = 0.0f;
    float r_ext_prev = 0.0f;

    for (int v = 0; v < visits; ++v) {
        int lv = life * visits + v;
        int gt = d_gaps[lv];
        float ux_gap = uh_p19 * r_ext_prev;
        for (int tk = 0; tk < gt; ++tk) {
            s_h[tid] = h;
            __syncthreads();
            h = rec_step_from_shared(tid, mb, s_h, wloc, wcross, ic, bh_i + ux_gap, tau_i, om_tau_i, h);
        }

        for (int s = 0; s < h_steps; ++s) {
            if (s > 0) {
                for (int tk = 0; tk < delay_ticks; ++tk) {
                    s_h[tid] = h;
                    __syncthreads();
                    h = rec_step_from_shared(tid, mb, s_h, wloc, wcross, ic, bh_i, tau_i, om_tau_i, h);
                }
                if (ablate_code == 2 || ablate_code == 3) h = 0.0f;
            }

            if (tid < P_DIM) {
                int src_p = s_pp[tid];
                if (src_p < P_EXT) {
                    if (s == 0) {
                        s_x[tid] = d_xstep0[lv * P_EXT + src_p];
                    } else if (s == 1) {
                        s_x[tid] = d_xstep1cond[(lv * A_DIM + sh_alog[0]) * P_EXT + src_p];
                    } else {
                        s_x[tid] = d_xstep2[lv * P_EXT + src_p];
                    }
                } else if (src_p == (P_DIM - 2)) {
                    s_x[tid] = 1.0f;
                } else {
                    s_x[tid] = (s == 0) ? r_ext_prev : 0.0f;
                }
            }
            __syncthreads();
            float ux = 0.0f;
            for (int p = 0; p < P_DIM; ++p) ux += d_Uh[tid * P_DIM + p] * s_x[p];
            for (int tk = 0; tk < s_ticks; ++tk) {
                s_h[tid] = h;
                __syncthreads();
                h = rec_step_from_shared(tid, mb, s_h, wloc, wcross, ic, bh_i + ux, tau_i, om_tau_i, h);
            }

            h_ema = (v == 0 && s == 0) ? h : (0.82f * h_ema + 0.18f * h);
            float kn = dev_relu_key_64(h - h_ema, s_warp);
            sh_kn[s][tid] = kn;
            if (life == 0 && out_kn0 != nullptr) out_kn0[(v * h_steps + s) * H_DIM + tid] = kn;

            block_sum4_to_shared(
                d_Wah[0 * H_DIM + tid] * h,
                d_Wah[1 * H_DIM + tid] * h,
                d_Wah[2 * H_DIM + tid] * h,
                d_Wah[3 * H_DIM + tid] * h,
                s_red4, s_slow, d_ba
            );
            if (fast_active) {
                block_sum4_vals(fc0 * kn, fc1 * kn, fc2 * kn, fc3 * kn, s_red4, s_fast);
            } else if (tid == 0) {
                s_fast[0] = s_fast[1] = s_fast[2] = s_fast[3] = 0.0f;
            }
            __syncthreads();

            sample_action_4_shared(
                s_slow, s_fast, s_inv_act, d_draws[lv * h_steps + s], 0.0f, s_act, s_sp
            );
            if (tid == 0) {
                sh_alog[s] = s_act[0];
                sh_aphys[s] = s_act[1];
                #pragma unroll
                for (int a = 0; a < A_DIM; ++a) sh_slow_p[s][a] = s_sp[a];
            }
            __syncthreads();
        }

        if (tid == 0) {
            if (h_steps >= 2) {
                if (sh_alog[0] == 2) s_ev[5] += 1.0f;
                else if (sh_alog[0] == 3) s_ev[6] += 1.0f;
            }
            int t0_v = (int)d_tgt0[lv];
            int unsuper = (t0_v < 0) ? 1 : 0;
            int hits = (!unsuper && sh_alog[0] == t0_v) ? 1 : 0;
            s_ev[1] += (float)hits;
            int h1_ok = 0;
            float sc1 = 1.0f;
            int t1_valid = 0;
            if (h_steps >= 2) {
                int t1_v = (int)d_tgt1cond[lv * A_DIM + sh_alog[0]];
                sc1 = d_r1scalecond[lv * A_DIM + sh_alog[0]];
                if (t1_v >= 0) {
                    t1_valid = 1;
                    if (sh_alog[1] == t1_v) h1_ok = 1;
                }
                s_ev[2] += (float)h1_ok;
                hits += h1_ok;
            }
            if (h_steps >= 3 && sh_alog[2] == (int)d_tgt2[lv]) hits += 1;

            float exact = unsuper
                ? ((sh_alog[0] == 2 && h1_ok == 1) ? 1.0f : 0.0f)
                : ((hits == h_steps) ? 1.0f : 0.0f);
            s_ev[0] += exact;
            float om = (float)d_isopp[lv];
            s_ev[3] += exact * om;
            s_ev[4] += om;

            float r_term;
            if (unsuper) {
                r_term = t1_valid ? (sc1 * (2.0f * (float)h1_ok - 1.0f)) : 0.0f;
            } else {
                float miss_frac = (float)(h_steps - hits) / (float)h_steps;
                r_term = (hits == h_steps) ? 1.0f : -(miss_frac * miss_frac);
            }
            s_ev[7] = r_term;
        }
        __syncthreads();

        float r_term = s_ev[7];
        r_ext_prev = r_term;

        float p_slow_ch = 0.0f;
        for (int s = 0; s < h_steps; ++s) p_slow_ch += sh_slow_p[s][sh_aphys[s]];
        p_slow_ch /= (float)h_steps;
        float u_v = fminf(1.40f, fmaxf(0.0f, 0.85f - r_term * (2.0f * p_slow_ch - 1.0f)));
        shock_ema = (v == 0) ? u_v : (0.85f * shock_ema + 0.15f * u_v);

        if (fast_active) {
            float gate_eff = use_meta_plasticity
                ? fmaxf(0.70f, fminf(1.65f, 0.70f + 1.40f * fmaxf(0.0f, shock_ema - 0.25f)))
                : fixed_gate_f;
            float eta_f_eff = use_meta_plasticity
                ? fmaxf(0.50f, fminf(3.20f, 0.50f + 4.50f * fmaxf(0.0f, shock_ema - 0.25f)))
                : fixed_eta_f;

            float sgn_r = (r_term > 0.0f) ? 1.0f : ((r_term < 0.0f) ? -1.0f : 0.0f);
            int k_start = multi_step ? 0 : (h_steps - 1);
            float tr_ck = 0.0f;
            float eu0 = 0.0f, eu1 = 0.0f, eu2 = 0.0f, eu3 = 0.0f;
            float fck0 = 0.0f, fck1 = 0.0f, fck2 = 0.0f, fck3 = 0.0f;
            for (int s = k_start; s < h_steps; ++s) {
                float w_el = powf(elig_gamma, (float)(h_steps - 1 - s));
                float k_val = sh_kn[s][tid];
                float kn_n2 = block_sum_64(k_val * k_val, s_warp);
                tr_ck += w_el * kn_n2;
                block_sum4_vals(fc0 * k_val, fc1 * k_val, fc2 * k_val, fc3 * k_val, s_red4, s_fast);
                zero_sum_fast_target_4_shared(sgn_r, sh_aphys[s], sh_slow_p[s], s_eff, 0.05f);
                eu0 += w_el * s_eff[0] * k_val;
                eu1 += w_el * s_eff[1] * k_val;
                eu2 += w_el * s_eff[2] * k_val;
                eu3 += w_el * s_eff[3] * k_val;
                fck0 += w_el * s_fast[0] * k_val;
                fck1 += w_el * s_fast[1] * k_val;
                fck2 += w_el * s_fast[2] * k_val;
                fck3 += w_el * s_fast[3] * k_val;
            }
            float g_eff = fminf(0.92f, gate_eff * fabsf(r_term) / fmaxf(1.0f, tr_ck));
            fc0 = fmaxf(-3.5f, fminf(3.5f, 0.96f * fc0 + g_eff * (eta_f_eff * eu0 - fck0)));
            fc1 = fmaxf(-3.5f, fminf(3.5f, 0.96f * fc1 + g_eff * (eta_f_eff * eu1 - fck1)));
            fc2 = fmaxf(-3.5f, fminf(3.5f, 0.96f * fc2 + g_eff * (eta_f_eff * eu2 - fck2)));
            fc3 = fmaxf(-3.5f, fminf(3.5f, 0.96f * fc3 + g_eff * (eta_f_eff * eu3 - fck3)));
        }
    }

    if (tid == 0) {
        out_exact[life] = s_ev[0];
        out_step0[life] = s_ev[1];
        out_step1[life] = s_ev[2];
        out_opp_hits[life] = s_ev[3];
        out_opp_cnt[life] = s_ev[4];
        out_probe_cnt[life] = s_ev[5];
        out_tv_cnt[life] = s_ev[6];
    }
}
"""
    )
    return src.encode("utf-8")


def _get_v4_b4_functions(device: torch.device):
    dev_idx = 0 if device.index is None else int(device.index)
    return get_cached_nvrtc_functions(
        _V4_B4_MODULES,
        (dev_idx, V4_H_DIM, V4_PORTS),
        device,
        _v4_unified_kernel_source,
        b"self_evolving_v4_unified.cu",
        (b"fused_v4_unified_train_block", b"fused_v4_unified_eval_batch"),
    )


def cuda_v4_unified_available(device: torch.device | str | None = None) -> bool:
    """Return True if standalone B4 NVRTC kernels compile and load cleanly."""
    return check_nvrtc_available(device, _get_v4_b4_functions)


class FusedV4UnifiedRunner(V4FusedRunnerBase):
    """Zero-spill NVRTC runner for Wave B4 unified organism train & eval."""

    _EVAL_LIFE_BUFS = ("ev_exact", "ev_step0", "ev_step1", "ev_opp_hits", "ev_opp_cnt", "ev_probe_cnt", "ev_tv_cnt")

    def __init__(self, device: torch.device | str = "cuda") -> None:
        super().__init__(device, _get_v4_b4_functions)
        self.out_cov_h_dec = torch.zeros((V4_H_DIM + 1, V4_H_DIM + 1), device=self.device, dtype=torch.float32)
        self.out_stats = torch.zeros((5,), device=self.device, dtype=torch.float32)
        self._init_eval_life_buffers(64, self._EVAL_LIFE_BUFS)
        self._ensure_eval_kn0(256)

    @torch.no_grad()
    def train_block(
        self,
        params: dict[str, torch.Tensor],
        state: dict[str, Any],
        *,
        x_step0: torch.Tensor,
        x_step1_cond: torch.Tensor,
        x_step2: torch.Tensor,
        r0_cond: torch.Tensor,
        tgt0: torch.Tensor,
        tgt1_cond: torch.Tensor,
        r1_scale_cond: torch.Tensor,
        tgt2: torch.Tensor,
        gap_ticks: torch.Tensor,
        draws: torch.Tensor,
        shuf_r: torch.Tensor | None,
        xi: torch.Tensor | None,
        h_steps: int,
        port_perm: torch.Tensor | None = None,
        action_perm: torch.Tensor | None = None,
        s_ticks: int = 2,
        delay_ticks: int = 1,
        sigma_eff: float = 0.16,
        curiosity_mode: str = "temporal_lp",
        trace_mode: str = "multi_step",
        elig_gamma: float = 0.92,
        lp_beta: float = 3.20,
        fixed_gate_f: float = 1.35,
        fixed_eta_f: float = 2.80,
        use_meta_plasticity: bool = True,
        use_slow: bool = True,
        use_fast: bool = True,
    ) -> dict[str, torch.Tensor]:
        if trace_mode not in ("multi_step", "single_step"):
            raise ValueError(f"Unsupported trace_mode {trace_mode!r}")
        if curiosity_mode not in ("none", "temporal_lp", "var_curiosity"):
            raise ValueError(f"Unsupported curiosity_mode {curiosity_mode!r}")
        v_n = int(tgt0.shape[0])
        curiosity_code = {"none": 0, "temporal_lp": 1, "var_curiosity": 2}[curiosity_mode]
        param_ptrs, perm_ptrs, base_refs = self._pack_base_params(params, port_perm, action_perm)
        refs: list[Any] = [*base_refs]
        state_keys = ("h", "h_ema", "F", "W_pred", "mean_x", "mean_y", "mse_slow", "mse_fast", "cnt_a", "scalars", "r_prev", "init_flag")
        c_args = [
            *param_ptrs,
            *[ctypes.c_uint64(state[k].data_ptr()) for k in state_keys],
            _cptr(x_step0, refs),
            _cptr(x_step1_cond, refs),
            _cptr(x_step2, refs),
            _cptr(r0_cond, refs),
            _cptr(tgt0, refs, dtype=torch.long),
            _cptr(tgt1_cond, refs, dtype=torch.long),
            _cptr(r1_scale_cond, refs),
            _cptr(tgt2, refs, dtype=torch.long),
            _cptr(gap_ticks, refs, dtype=torch.int32),
            _cptr(draws, refs),
            _cptr(shuf_r, refs),
            _cptr(xi, refs),
            *perm_ptrs,
            *self._base_grad_ptrs(),
            ctypes.c_uint64(self.out_cov_h_dec.data_ptr()),
            ctypes.c_uint64(self.out_stats.data_ptr()),
            ctypes.c_int(v_n),
            ctypes.c_int(int(h_steps)),
            ctypes.c_int(int(s_ticks)),
            ctypes.c_int(int(delay_ticks)),
            ctypes.c_float(float(sigma_eff)),
            ctypes.c_float(float(elig_gamma)),
            ctypes.c_float(float(lp_beta)),
            ctypes.c_float(float(fixed_gate_f)),
            ctypes.c_float(float(fixed_eta_f)),
            ctypes.c_int(curiosity_code),
            ctypes.c_int(1 if trace_mode == "multi_step" else 0),
            ctypes.c_int(1 if use_meta_plasticity else 0),
            ctypes.c_int(1 if use_slow else 0),
            ctypes.c_int(1 if use_fast else 0),
        ]
        _launch(self.backend, self.fn_train, (1, 1, 1), (V4_H_DIM, 1, 1), c_args, self.device)
        return {
            **self._base_grad_outputs(),
            "cov_h_dec": self.out_cov_h_dec,
            "ep_hits": self.out_stats[0],
            "ep_slow_r": self.out_stats[1],
            "ep_ext_r": self.out_stats[2],
            "ep_probe": self.out_stats[3],
            "ep_tv": self.out_stats[4],
        }

    @torch.no_grad()
    def eval_batch(
        self,
        params: dict[str, torch.Tensor],
        *,
        x_step0: torch.Tensor,
        x_step1_cond: torch.Tensor,
        x_step2: torch.Tensor,
        tgt0: torch.Tensor,
        tgt1_cond: torch.Tensor,
        r1_scale_cond: torch.Tensor,
        tgt2: torch.Tensor,
        is_opp: torch.Tensor,
        gap_ticks: torch.Tensor,
        draws: torch.Tensor,
        h_steps: int,
        port_perm: torch.Tensor | None = None,
        action_perm: torch.Tensor | None = None,
        s_ticks: int = 2,
        delay_ticks: int = 1,
        trace_mode: str = "multi_step",
        elig_gamma: float = 0.92,
        use_meta_plasticity: bool = True,
        fixed_gate_f: float = 1.35,
        fixed_eta_f: float = 2.80,
        use_fast: bool = True,
        ablate: str | None = None,
        ctx_step_id: torch.Tensor | None = None,
    ) -> dict[str, float]:
        if trace_mode not in ("multi_step", "single_step"):
            raise ValueError(f"Unsupported trace_mode {trace_mode!r}")
        if ablate not in (None, "zero_F", "zero_h_step", "zero_F_h_step"):
            raise ValueError(f"Unsupported ablation {ablate!r}")
        lives, visits = int(tgt0.shape[0]), int(tgt0.shape[1])
        self._ensure_eval_life_buffers(lives, self._EVAL_LIFE_BUFS)
        self._ensure_eval_kn0(visits * int(h_steps))

        param_ptrs, perm_ptrs, base_refs = self._pack_base_params(params, port_perm, action_perm)
        refs: list[Any] = [*base_refs]
        ablate_code = {None: 0, "zero_F": 1, "zero_h_step": 2, "zero_F_h_step": 3}[ablate]
        fast_active = 1 if (use_fast and ablate not in ("zero_F", "zero_F_h_step")) else 0

        c_args = [
            *param_ptrs,
            *perm_ptrs,
            _cptr(x_step0, refs),
            _cptr(x_step1_cond, refs),
            _cptr(x_step2, refs),
            _cptr(tgt0, refs, dtype=torch.long),
            _cptr(tgt1_cond, refs, dtype=torch.long),
            _cptr(r1_scale_cond, refs),
            _cptr(tgt2, refs, dtype=torch.long),
            _cptr(is_opp, refs, dtype=torch.int32),
            _cptr(gap_ticks, refs, dtype=torch.int32),
            _cptr(draws, refs),
            ctypes.c_uint64(self.ev_exact.data_ptr()),
            ctypes.c_uint64(self.ev_step0.data_ptr()),
            ctypes.c_uint64(self.ev_step1.data_ptr()),
            ctypes.c_uint64(self.ev_opp_hits.data_ptr()),
            ctypes.c_uint64(self.ev_opp_cnt.data_ptr()),
            ctypes.c_uint64(self.ev_probe_cnt.data_ptr()),
            ctypes.c_uint64(self.ev_tv_cnt.data_ptr()),
            ctypes.c_uint64(self.ev_kn0.data_ptr()),
            ctypes.c_int(lives),
            ctypes.c_int(visits),
            ctypes.c_int(int(h_steps)),
            ctypes.c_int(int(s_ticks)),
            ctypes.c_int(int(delay_ticks)),
            ctypes.c_float(float(elig_gamma)),
            ctypes.c_int(1 if trace_mode == "multi_step" else 0),
            ctypes.c_int(1 if use_meta_plasticity else 0),
            ctypes.c_float(float(fixed_gate_f)),
            ctypes.c_float(float(fixed_eta_f)),
            ctypes.c_int(fast_active),
            ctypes.c_int(ablate_code),
        ]
        _launch(self.backend, self.fn_eval, (lives, 1, 1), (V4_H_DIM, 1, 1), c_args, self.device)
        ctx_slice = ctx_step_id[0, 4:visits, :] if (ctx_step_id is not None and int(ctx_step_id.shape[1]) >= visits) else None
        cos_kn = self._compute_eval_cos_kn(4 * int(h_steps), visits * int(h_steps), ctx_slice)
        denom = float(lives * visits)
        return {
            "exact_acc": float(self.ev_exact[:lives].sum().item()) / denom,
            "step0_acc": float(self.ev_step0[:lives].sum().item()) / denom,
            "step1_acc": (float(self.ev_step1[:lives].sum().item()) / denom) if int(h_steps) >= 2 else 0.0,
            "opp_acc": float(self.ev_opp_hits[:lives].sum().item()) / max(1.0, float(self.ev_opp_cnt[:lives].sum().item())),
            "probe_rate": (float(self.ev_probe_cnt[:lives].sum().item()) / denom) if int(h_steps) >= 2 else 0.0,
            "tv_rate": (float(self.ev_tv_cnt[:lives].sum().item()) / denom) if int(h_steps) >= 2 else 0.0,
            "cos_kn": cos_kn,
        }
