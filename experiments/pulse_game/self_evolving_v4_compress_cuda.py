"""Zero-spill standalone NVRTC kernels for Wave B2 (`self-evolving-v4`) 20-era compression.

Reuses `_get_nvrtc_backend` and `_launch` from `self_evolving_cuda.py` without modifying
that legacy V3 file. Both `fused_v4_compress_train_block` (`grid=1, block=64`) and
`fused_v4_compress_eval_batch` (`grid=lives, block=64`) keep recurrent rows and
fast-weight columns register-resident with `local_spill_bytes == 0`.
"""

from __future__ import annotations

import ctypes
from typing import Any

import torch

from .self_evolving_cuda import _get_nvrtc_backend, _launch
from .v4_core import V4_ACTION_DIM, V4_BLOCK_SIZE, V4_D_CROSS, V4_H_DIM, V4_N_BLOCKS, V4_P_EXT, V4_PORTS

_V4_B2_MODULES: dict[tuple[int, int, int], tuple[ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]] = {}


def _v4_compress_kernel_source() -> bytes:
    src = r"""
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

__device__ __forceinline__ float block_sum_64(float v, float* s_warp) {
    unsigned int mask = 0xFFFFFFFFu;
    v += __shfl_xor_sync(mask, v, 16);
    v += __shfl_xor_sync(mask, v, 8);
    v += __shfl_xor_sync(mask, v, 4);
    v += __shfl_xor_sync(mask, v, 2);
    v += __shfl_xor_sync(mask, v, 1);
    int tid = threadIdx.x;
    if ((tid & 31) == 0) {
        s_warp[tid >> 5] = v;
    }
    __syncthreads();
    float tot = s_warp[0] + s_warp[1];
    __syncthreads();
    return tot;
}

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

__device__ __forceinline__ void block_sum4_vals(
    float v0, float v1, float v2, float v3,
    float s_red4[A_DIM][2],
    float* s_out4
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
        s_out4[0] = s_red4[0][0] + s_red4[0][1];
        s_out4[1] = s_red4[1][0] + s_red4[1][1];
        s_out4[2] = s_red4[2][0] + s_red4[2][1];
        s_out4[3] = s_red4[3][0] + s_red4[3][1];
    }
    __syncthreads();
}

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
    return src.encode("utf-8")


def _get_v4_b2_functions(device: torch.device):
    dev_idx = 0 if device.index is None else int(device.index)
    key = (dev_idx, V4_H_DIM, V4_PORTS)
    cached = _V4_B2_MODULES.get(key)
    if cached is not None:
        return cached
    backend = _get_nvrtc_backend()
    src = _v4_compress_kernel_source()
    res = backend._compile_and_load(
        dev_idx,
        src,
        b"self_evolving_v4_compress.cu",
        (b"fused_v4_compress_train_block", b"fused_v4_compress_eval_batch"),
    )
    _V4_B2_MODULES[key] = res
    return res


def cuda_v4_compress_available(device: torch.device | str | None = None) -> bool:
    """Return True if Wave B2 standalone NVRTC kernels compile and load cleanly."""
    if not torch.cuda.is_available():
        return False
    dev = torch.device("cuda" if device is None else device)
    if dev.type != "cuda":
        return False
    try:
        _get_v4_b2_functions(dev)
        return True
    except Exception:
        return False


class FusedV4CompressRunner:
    """Zero-spill NVRTC runner for Wave B2 20-era compression train & eval."""

    def __init__(self, device: torch.device | str = "cuda") -> None:
        self.device = torch.device(device)
        self.backend = _get_nvrtc_backend()
        _, self.fn_train, self.fn_eval = _get_v4_b2_functions(self.device)
        dev = self.device
        self.out_g_wloc = torch.zeros((V4_N_BLOCKS, V4_BLOCK_SIZE, V4_BLOCK_SIZE), device=dev, dtype=torch.float32)
        self.out_g_wcross = torch.zeros((V4_H_DIM, V4_D_CROSS), device=dev, dtype=torch.float32)
        self.out_g_uh = torch.zeros((V4_H_DIM, V4_PORTS), device=dev, dtype=torch.float32)
        self.out_g_bh = torch.zeros((V4_H_DIM,), device=dev, dtype=torch.float32)
        self.out_g_wah = torch.zeros((V4_ACTION_DIM, V4_H_DIM), device=dev, dtype=torch.float32)
        self.out_g_ba = torch.zeros((V4_ACTION_DIM,), device=dev, dtype=torch.float32)
        self.out_cov_x = torch.zeros((V4_PORTS, V4_PORTS), device=dev, dtype=torch.float32)
        self.out_cov_h = torch.zeros((V4_H_DIM + 1, V4_H_DIM + 1), device=dev, dtype=torch.float32)
        self.out_cov_h_dec = torch.zeros((V4_H_DIM + 1, V4_H_DIM + 1), device=dev, dtype=torch.float32)
        self.out_stats = torch.zeros((2,), device=dev, dtype=torch.float32)

        self.eval_cap_l = 64
        self.eval_cap_v = 32
        self.ev_acc = torch.zeros((self.eval_cap_l,), device=dev, dtype=torch.float32)
        self.ev_opp_hits = torch.zeros((self.eval_cap_l,), device=dev, dtype=torch.float32)
        self.ev_opp_cnt = torch.zeros((self.eval_cap_l,), device=dev, dtype=torch.float32)
        self.ev_kn0 = torch.zeros((self.eval_cap_v, V4_H_DIM), device=dev, dtype=torch.float32)

    def kernel_attributes(self) -> dict[str, dict[str, int]]:
        """Inspect compiled kernel registers, shared memory, and `local_spill_bytes`."""
        return {
            "train": self.backend.kernel_attributes(self.fn_train),
            "eval": self.backend.kernel_attributes(self.fn_eval),
        }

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
        dev = self.device
        v_n = int(tgt.shape[0])
        perm_p = port_perm.to(device=dev, dtype=torch.int32).contiguous() if port_perm is not None else None
        perm_a = action_perm.to(device=dev, dtype=torch.int32).contiguous() if action_perm is not None else None

        c_args = [
            ctypes.c_uint64(params["W_loc"].contiguous().data_ptr()),
            ctypes.c_uint64(params["W_cross"].contiguous().data_ptr()),
            ctypes.c_uint64(params["idx_cross"].to(dtype=torch.long).contiguous().data_ptr()),
            ctypes.c_uint64(params["U_h"].contiguous().data_ptr()),
            ctypes.c_uint64(params["b_h"].contiguous().data_ptr()),
            ctypes.c_uint64(params["W_ah"].contiguous().data_ptr()),
            ctypes.c_uint64(params["b_a"].contiguous().data_ptr()),
            ctypes.c_uint64(params["tau_h"].contiguous().data_ptr()),
            ctypes.c_uint64(state["h"].data_ptr()),
            ctypes.c_uint64(state["h_ema"].data_ptr()),
            ctypes.c_uint64(state["F"].data_ptr()),
            ctypes.c_uint64(state["scalars"].data_ptr()),
            ctypes.c_uint64(state["init_flag"].data_ptr()),
            ctypes.c_uint64(x1_ext.contiguous().data_ptr()),
            ctypes.c_uint64(x2_ext.contiguous().data_ptr()),
            ctypes.c_uint64(tgt.to(dtype=torch.long).contiguous().data_ptr()),
            ctypes.c_uint64(gap_ticks.to(dtype=torch.int32).contiguous().data_ptr()),
            ctypes.c_uint64(draws.contiguous().data_ptr()),
            ctypes.c_uint64(shuf_r.contiguous().data_ptr() if shuf_r is not None else 0),
            ctypes.c_uint64(xi1.contiguous().data_ptr() if xi1 is not None else 0),
            ctypes.c_uint64(xi2.contiguous().data_ptr() if xi2 is not None else 0),
            ctypes.c_uint64(perm_p.data_ptr() if perm_p is not None else 0),
            ctypes.c_uint64(perm_a.data_ptr() if perm_a is not None else 0),
            ctypes.c_uint64(self.out_g_wloc.data_ptr()),
            ctypes.c_uint64(self.out_g_wcross.data_ptr()),
            ctypes.c_uint64(self.out_g_uh.data_ptr()),
            ctypes.c_uint64(self.out_g_bh.data_ptr()),
            ctypes.c_uint64(self.out_g_wah.data_ptr()),
            ctypes.c_uint64(self.out_g_ba.data_ptr()),
            ctypes.c_uint64(self.out_cov_x.data_ptr()),
            ctypes.c_uint64(self.out_cov_h.data_ptr()),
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
        _launch(self.backend, self.fn_train, (1, 1, 1), (V4_H_DIM, 1, 1), c_args, dev)
        return {
            "g_W_loc": self.out_g_wloc,
            "g_W_cross": self.out_g_wcross,
            "g_U_h": self.out_g_uh,
            "g_b_h": self.out_g_bh,
            "g_W_ah": self.out_g_wah,
            "g_b_a": self.out_g_ba,
            "cov_x": self.out_cov_x,
            "cov_h": self.out_cov_h,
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
        dev = self.device
        lives, visits = int(tgt.shape[0]), int(tgt.shape[1])
        if lives > self.eval_cap_l:
            self.eval_cap_l = lives
            self.ev_acc = torch.zeros((lives,), device=dev, dtype=torch.float32)
            self.ev_opp_hits = torch.zeros((lives,), device=dev, dtype=torch.float32)
            self.ev_opp_cnt = torch.zeros((lives,), device=dev, dtype=torch.float32)
        if visits > self.eval_cap_v:
            self.eval_cap_v = visits
            self.ev_kn0 = torch.zeros((visits, V4_H_DIM), device=dev, dtype=torch.float32)

        self.ev_acc[:lives].zero_()
        self.ev_opp_hits[:lives].zero_()
        self.ev_opp_cnt[:lives].zero_()
        self.ev_kn0[:visits].zero_()

        perm_p = port_perm.to(device=dev, dtype=torch.int32).contiguous() if port_perm is not None else None
        perm_a = action_perm.to(device=dev, dtype=torch.int32).contiguous() if action_perm is not None else None
        ablate_code = 0 if ablate is None else (1 if ablate == "zero_F" else 2)
        fast_active = 1 if (use_fast and ablate != "zero_F") else 0

        c_args = [
            ctypes.c_uint64(params["W_loc"].contiguous().data_ptr()),
            ctypes.c_uint64(params["W_cross"].contiguous().data_ptr()),
            ctypes.c_uint64(params["idx_cross"].to(dtype=torch.long).contiguous().data_ptr()),
            ctypes.c_uint64(params["U_h"].contiguous().data_ptr()),
            ctypes.c_uint64(params["b_h"].contiguous().data_ptr()),
            ctypes.c_uint64(params["W_ah"].contiguous().data_ptr()),
            ctypes.c_uint64(params["b_a"].contiguous().data_ptr()),
            ctypes.c_uint64(params["tau_h"].contiguous().data_ptr()),
            ctypes.c_uint64(perm_p.data_ptr() if perm_p is not None else 0),
            ctypes.c_uint64(perm_a.data_ptr() if perm_a is not None else 0),
            ctypes.c_uint64(x1_ext.contiguous().data_ptr()),
            ctypes.c_uint64(x2_ext.contiguous().data_ptr()),
            ctypes.c_uint64(tgt.to(dtype=torch.long).contiguous().data_ptr()),
            ctypes.c_uint64(is_opp.to(dtype=torch.int32).contiguous().data_ptr()),
            ctypes.c_uint64(gap_ticks.to(dtype=torch.int32).contiguous().data_ptr()),
            ctypes.c_uint64(draws.contiguous().data_ptr()),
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
        _launch(self.backend, self.fn_eval, (lives, 1, 1), (V4_H_DIM, 1, 1), c_args, dev)

        cos_kn = 0.0
        if visits > 4:
            kstack = self.ev_kn0[4:visits]
            if kstack.shape[0] >= 2:
                sims = (kstack @ kstack.transpose(0, 1)).clamp(-1.0, 1.0)
                if ctx_id is not None and int(ctx_id.shape[1]) >= visits:
                    c0 = ctx_id[0, 4:visits].to(device=dev)
                    diff_mask = c0.unsqueeze(1) != c0.unsqueeze(0)
                    mask = (
                        diff_mask.to(torch.float32)
                        if bool(diff_mask.any().item())
                        else (1.0 - torch.eye(kstack.shape[0], device=dev))
                    )
                else:
                    mask = 1.0 - torch.eye(kstack.shape[0], device=dev)
                cos_kn = float((sims.abs() * mask).sum().item() / mask.sum().clamp_min(1.0).item())

        denom = float(lives * visits)
        return {
            "acc": float(self.ev_acc[:lives].sum().item()) / denom,
            "opp_acc": float(self.ev_opp_hits[:lives].sum().item()) / max(1.0, float(self.ev_opp_cnt[:lives].sum().item())),
            "cos_kn": cos_kn,
        }
