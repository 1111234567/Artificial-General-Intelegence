"""Zero-spill standalone NVRTC kernels for Pillar V5-1 (`v5_sleep_dendrite`).

Implements `fused_v5_sleep_train_block` (`grid=1, block=64`) and
`fused_v5_sleep_eval_batch` (`grid=lives, block=64`) with dual somatic-dendritic
compartments (`h`, `d`, `ux_rest`, `kappa_d`), exact FP32 parity against
`eager_v5_sleep_train_block` / `eager_v5_sleep_eval_batch`, and `local_spill_bytes == 0`.
Reuses `_get_nvrtc_backend` and `_launch` from `self_evolving_cuda.py` cleanly.
"""

from __future__ import annotations

import ctypes
from typing import Any

import torch

from .self_evolving_cuda import _get_nvrtc_backend, _launch
from .v4_core import V4_ACTION_DIM, V4_BLOCK_SIZE, V4_D_CROSS, V4_H_DIM, V4_N_BLOCKS, V4_P_EXT, V4_PORTS

_V5_P1_MODULES: dict[tuple[int, int, int], tuple[ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]] = {}


def _v5_sleep_kernel_source() -> bytes:
    src = r"""
#define H_DIM 64
#define N_BLK 4
#define BLK_SZ 16
#define D_CROSS 8
#define P_DIM 20
#define P_EXT 18
#define A_DIM 4
#define MAX_H 3
#define EPS_V5 1e-4f
#define LOGIT_CAP 6.0f
#define SLOW_CAP 2.1f
#define V5_GAIN 2.5f
#define DEND_THETA 0.35f
#define DEND_SLOPE 24.0f
#define LP_THRESH 0.18f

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
    return a * rsqrtf(n2 + EPS_V5);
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
        float c0 = LOGIT_CAP * tanhf((V5_GAIN * (s_slow[i0] + s_fast[i0])) / LOGIT_CAP);
        float c1 = LOGIT_CAP * tanhf((V5_GAIN * (s_slow[i1] + s_fast[i1])) / LOGIT_CAP);
        float c2 = LOGIT_CAP * tanhf((V5_GAIN * (s_slow[i2] + s_fast[i2])) / LOGIT_CAP);
        float c3 = LOGIT_CAP * tanhf((V5_GAIN * (s_slow[i3] + s_fast[i3])) / LOGIT_CAP);
        float mx = fmaxf(fmaxf(c0, c1), fmaxf(c2, c3));
        float e0 = expf(c0 - mx), e1 = expf(c1 - mx), e2 = expf(c2 - mx), e3 = expf(c3 - mx);
        float inv_e = 1.0f / fmaxf(e0 + e1 + e2 + e3, 1e-8f);
        float p0 = e0 * inv_e, p1 = e1 * inv_e, p2 = e2 * inv_e;
        if (eps_exp > 0.0f) {
            float keep = 1.0f - eps_exp;
            float u_add = 0.25f * eps_exp;
            p0 = keep * p0 + u_add;
            p1 = keep * p1 + u_add;
            p2 = keep * p2 + u_add;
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

        float sc0 = LOGIT_CAP * tanhf((V5_GAIN * s_slow[0]) / LOGIT_CAP);
        float sc1 = LOGIT_CAP * tanhf((V5_GAIN * s_slow[1]) / LOGIT_CAP);
        float sc2 = LOGIT_CAP * tanhf((V5_GAIN * s_slow[2]) / LOGIT_CAP);
        float sc3 = LOGIT_CAP * tanhf((V5_GAIN * s_slow[3]) / LOGIT_CAP);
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
        if (out_covh != nullptr) out_covh[tid * (H_DIM + 1) + j] += vv;
        if (out_covh_dec != nullptr) out_covh_dec[tid * (H_DIM + 1) + j] += vv;
    }
    if (out_covh != nullptr) out_covh[tid * (H_DIM + 1) + H_DIM] += h_val;
    if (out_covh_dec != nullptr) out_covh_dec[tid * (H_DIM + 1) + H_DIM] += h_val;
    if (tid == 0) {
        for (int j = 0; j < H_DIM; ++j) {
            float sv = s_h[j];
            if (out_covh != nullptr) out_covh[H_DIM * (H_DIM + 1) + j] += sv;
            if (out_covh_dec != nullptr) out_covh_dec[H_DIM * (H_DIM + 1) + j] += sv;
        }
        if (out_covh != nullptr) out_covh[H_DIM * (H_DIM + 1) + H_DIM] += 1.0f;
        if (out_covh_dec != nullptr) out_covh_dec[H_DIM * (H_DIM + 1) + H_DIM] += 1.0f;
    }
    __syncthreads();
}

__device__ __forceinline__ void dual_compartment_step(
    int tid, int mb,
    float* s_h,
    const float* wloc,
    const float* wcross,
    const int* ic,
    float bh_i,
    float tau_i,
    float om_tau_i,
    float ux,
    float vn,
    float kd_i,
    float wsd_i,
    float gsd_i,
    float taud_i,
    float den_scale,
    int dend_active,
    float* s_warp,
    float& h,
    float& d_st,
    float& ux_rest
) {
    s_h[tid] = h;
    __syncthreads();
    float acc = bh_i + ux + vn + (dend_active ? (kd_i * d_st) : 0.0f);
    int base_b = mb * BLK_SZ;
    #pragma unroll
    for (int j = 0; j < BLK_SZ; ++j) acc += wloc[j] * s_h[base_b + j];
    #pragma unroll
    for (int k = 0; k < D_CROSS; ++k) acc += wcross[k] * s_h[ic[k]];
    h = om_tau_i * h + tau_i * tanhf(acc);

    if (dend_active) {
        float diff = ux - ux_rest;
        float ms_sq = block_sum_64(diff * diff, s_warp) * (1.0f / 64.0f);
        float dev_rms = sqrtf(fmaxf(ms_sq, 1e-12f));
        float sal = dev_rms / den_scale;
        float g_d = 1.0f / (1.0f + expf(-DEND_SLOPE * (sal - DEND_THETA)));
        float g_eff = fminf(0.95f, fmaxf(0.0f, gsd_i * g_d));
        d_st = (1.0f - taud_i) * (1.0f - g_eff) * d_st + g_eff * tanhf(wsd_i * diff);
        float rest_a = 0.03f * (1.0f - 0.85f * g_d);
        ux_rest = (1.0f - rest_a) * ux_rest + rest_a * ux;
    } else {
        d_st = 0.0f;
        __syncthreads();
    }
}

extern "C" __global__ void fused_v5_sleep_train_block(
    const float* __restrict__ d_Wloc,
    const float* __restrict__ d_Wcross,
    const long long* __restrict__ d_idxcross,
    const float* __restrict__ d_Uh,
    const float* __restrict__ d_bh,
    const float* __restrict__ d_Wah,
    const float* __restrict__ d_ba,
    const float* __restrict__ d_tau,
    const float* __restrict__ d_kd,
    const float* __restrict__ d_wsd,
    const float* __restrict__ d_gsd,
    const float* __restrict__ d_taud,
    float* __restrict__ d_h,
    float* __restrict__ d_d,
    float* __restrict__ d_uxrest,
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
    const float* __restrict__ d_dnoise,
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
    float* __restrict__ out_gkd,
    float* __restrict__ out_gwah,
    float* __restrict__ out_gba,
    float* __restrict__ out_covx,
    float* __restrict__ out_covh,
    float* __restrict__ out_covh_dec,
    float* __restrict__ out_stats,
    int v_n,
    int h_steps,
    int era_mode,
    int s_ticks,
    int delay_ticks,
    float den_scale,
    float sigma_eff,
    float elig_gamma,
    float lp_beta,
    int curiosity_code,
    int use_dendrite,
    int use_slow,
    int use_fast
) {
    int tid = threadIdx.x;
    int mb = tid >> 4;
    int ul = tid & 15;

    __shared__ float s_h[H_DIM];
    __shared__ float sh_hsum[MAX_H][H_DIM];
    __shared__ float sh_dsum[MAX_H][H_DIM];
    __shared__ float sh_hdec[MAX_H][H_DIM];
    __shared__ float sh_vn[MAX_H][H_DIM];
    __shared__ float sh_kn[MAX_H][H_DIM];
    __shared__ float sh_x[MAX_H][P_DIM];
    __shared__ float sh_dx[P_DIM];
    __shared__ float sh_xdn[P_DIM];
    __shared__ float sh_fk[MAX_H][A_DIM];
    __shared__ float sh_slow_phys[MAX_H][A_DIM];
    __shared__ float sh_slow_p[MAX_H][A_DIM];
    __shared__ int sh_alog[MAX_H];
    __shared__ int sh_aphys[MAX_H];
    __shared__ int sh_slowact[MAX_H];

    __shared__ float s_st[21];
    __shared__ int s_ist[2];
    __shared__ float s_warp[2];
    __shared__ float s_red4[A_DIM][2];
    __shared__ float s_sc[4];
    __shared__ int s_pp[P_DIM];
    __shared__ int s_inv_act[A_DIM];
    __shared__ int s_p18;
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
        if (mapped == (P_DIM - 2)) s_p18 = tid;
        if (mapped == (P_DIM - 1)) s_p19 = tid;
        for (int j = 0; j < P_DIM; ++j) out_covx[tid * P_DIM + j] = 0.0f;
    }
    if (tid < A_DIM) {
        int am = (d_ap != nullptr) ? d_ap[tid] : tid;
        s_inv_act[am] = tid;
        out_gba[tid] = 0.0f;
    }
    for (int j = 0; j < BLK_SZ; ++j) out_gwloc[tid * BLK_SZ + j] = 0.0f;
    for (int k = 0; k < D_CROSS; ++k) out_gwcross[tid * D_CROSS + k] = 0.0f;
    for (int p = 0; p < P_DIM; ++p) out_guh[tid * P_DIM + p] = 0.0f;
    out_gbh[tid] = 0.0f;
    out_gkd[tid] = 0.0f;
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
    float kd_i = d_kd[tid];
    float wsd_i = d_wsd[tid];
    float gsd_i = d_gsd[tid];
    float taud_i = d_taud[tid];
    float h = d_h[tid];
    float d_st = d_d[tid];
    float ux_rest = d_uxrest[tid];
    float h_ema = d_hema[tid];
    float uh_p18 = d_Uh[tid * P_DIM + s_p18];
    float uh_p19 = d_Uh[tid * P_DIM + s_p19];

    for (int v = 0; v < v_n; ++v) {
        int gt = d_gaps[v];
        float r_prev_now = s_st[6];
        float ux_gap = uh_p18 + uh_p19 * r_prev_now;
        for (int tk = 0; tk < gt; ++tk) {
            dual_compartment_step(
                tid, mb, s_h, wloc, wcross, ic, bh_i, tau_i, om_tau_i,
                ux_gap, 0.0f, kd_i, wsd_i, gsd_i, taud_i, den_scale, use_dendrite,
                s_warp, h, d_st, ux_rest
            );
        }

        if (tid == 0) s_st[7] = 0.0f;
        __syncthreads();
        float eps_exp = (use_slow && s_st[4] > 0.40f) ? 0.06f : 0.0f;

        for (int s = 0; s < h_steps; ++s) {
            if (s > 0) {
                float vn_prev = sh_vn[s - 1][tid];
                float hd_prev = 0.0f;
                float dd_prev = 0.0f;
                for (int tk = 0; tk < delay_ticks; ++tk) {
                    float hp = h;
                    float dp = d_st;
                    hd_prev += hp;
                    dd_prev += dp;
                    acc_covh_tick(hp, s_h, out_covh, nullptr, tid);
                    if (tid < P_DIM) {
                        int src_p = s_pp[tid];
                        if (src_p < P_EXT) {
                            sh_xdn[tid] = d_dnoise[((v * 2 + (s - 1)) * delay_ticks + tk) * P_EXT + src_p];
                        } else if (src_p == (P_DIM - 2)) {
                            sh_xdn[tid] = 1.0f;
                        } else {
                            sh_xdn[tid] = 0.0f;
                        }
                    }
                    __syncthreads();
                    float ux_d = 0.0f;
                    for (int p = 0; p < P_DIM; ++p) ux_d += d_Uh[tid * P_DIM + p] * sh_xdn[p];
                    dual_compartment_step(
                        tid, mb, s_h, wloc, wcross, ic, bh_i, tau_i, om_tau_i,
                        ux_d, vn_prev, kd_i, wsd_i, gsd_i, taud_i, den_scale, use_dendrite,
                        s_warp, h, d_st, ux_rest
                    );
                }
                sh_hsum[s - 1][tid] += hd_prev;
                sh_dsum[s - 1][tid] += dd_prev;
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

            if (s == 1 && era_mode == 1 && curiosity_code != 0) {
                int a0p = sh_aphys[0];
                float c_now = d_cnta[a0p];
                if (c_now < 1.0f) {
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
                                b_lp = fminf(1.0f, fmaxf(0.0f, (ms_new - mf_new) / (ms_new + 0.5f) - LP_THRESH));
                            } else {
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
                            float wn = 0.99f * d_Wpred[base_w + j] + alpha_p * err_t * sh_dx[j];
                            d_Wpred[base_w + j] = fmaxf(-3.0f, fminf(3.0f, wn));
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
            float d_sum = 0.0f;
            for (int tk = 0; tk < s_ticks; ++tk) {
                float hp = h;
                float dp = d_st;
                h_sum += hp;
                d_sum += dp;
                acc_covh_tick(hp, s_h, out_covh, nullptr, tid);
                dual_compartment_step(
                    tid, mb, s_h, wloc, wcross, ic, bh_i, tau_i, om_tau_i,
                    ux, vn, kd_i, wsd_i, gsd_i, taud_i, den_scale, use_dendrite,
                    s_warp, h, d_st, ux_rest
                );
            }
            float h_dec = h;
            acc_covh_tick(h_dec, s_h, out_covh, out_covh_dec, tid);
            sh_hsum[s][tid] = h_sum;
            sh_dsum[s][tid] = d_sum;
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
                s_slow, s_fast, s_inv_act, d_draws[v * MAX_H + s], eps_exp, s_act, s_sp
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
            if (h_steps >= 2 && era_mode == 1) {
                if (sh_alog[0] == 2) s_st[15] += 1.0f;
                else if (sh_alog[0] == 3) s_st[16] += 1.0f;
            }
            float exact = 0.0f;
            float r0_ext = 0.0f;
            float r_lin = 0.0f;
            float r_term = 0.0f;
            int match_cnt = 0;
            float p_slow_sum = 0.0f;
            int sc_len = h_steps;

            if (era_mode == 1) {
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
                for (int s = 0; s < h_steps; ++s) {
                    if (sh_slowact[s] == sh_alog[s]) match_cnt += 1;
                    p_slow_sum += sh_slow_p[s][sh_aphys[s]];
                }
            } else if (era_mode == 2) {
                int t1_v = (int)d_tgt1cond[v * A_DIM + sh_alog[0]];
                int hit1 = (sh_alog[1] == t1_v) ? 1 : 0;
                exact = (float)hit1;
                if (d_shufr != nullptr) {
                    r_lin = d_shufr[v];
                    r_term = d_shufr[v];
                } else {
                    r_lin = 2.0f * exact - 1.0f;
                    r_term = r_lin;
                }
                match_cnt = (sh_slowact[1] == sh_alog[1]) ? h_steps : 0;
                p_slow_sum = sh_slow_p[1][sh_aphys[1]];
                sc_len = 1;
            } else {
                int hits = (sh_alog[0] == (int)d_tgt0[v]) ? 1 : 0;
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
                for (int s = 0; s < h_steps; ++s) {
                    if (sh_slowact[s] == sh_alog[s]) match_cnt += 1;
                    p_slow_sum += sh_slow_p[s][sh_aphys[s]];
                }
            }

            s_st[12] += exact;
            s_st[14] += r_term;
            s_st[11] = r_term;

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
            if (era_mode == 1 && h_steps >= 2) {
                float r_s0_tot = powf(elig_gamma, (float)(h_steps - 1)) * r_lin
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
            s_st[20] = (era_mode == 1) ? (r_term + r0_ext) : r_term;

            float p_slow_chain = p_slow_sum / (float)sc_len;
            float u_v = fminf(1.40f, fmaxf(0.0f, 0.85f - r_term * (2.0f * p_slow_chain - 1.0f)));
            s_st[4] = (s_ist[0] == 0) ? u_v : (0.85f * s_st[4] + 0.15f * u_v);
            if (s_ist[0] == 0) s_ist[0] = 1;

            s_st[17] = fmaxf(0.70f, fminf(1.65f, 0.70f + 1.40f * fmaxf(0.0f, s_st[4] - 0.25f)));
            s_st[18] = fmaxf(0.50f, fminf(3.20f, 0.50f + 4.50f * fmaxf(0.0f, s_st[4] - 0.25f)));
            float inv_sig = (sigma_eff > 1e-4f) ? (1.0f / (2.5f * sigma_eff * sigma_eff)) : 0.0f;
            s_st[19] = (0.5f * adv_tot + 0.5f * adv_slow) * inv_sig;
        }
        __syncthreads();

        if (use_slow) {
            float sc_base = s_st[19];
            float adv_tot = s_st[8];
            float m_sig_0 = s_st[10];
            for (int s = 0; s < h_steps; ++s) {
                float w_el = powf(elig_gamma, (float)(h_steps - 1 - s));
                if (sigma_eff > 1e-4f) {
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
                    if (use_dendrite) {
                        out_gkd[tid] += c_v * sh_dsum[s][tid];
                    }
                }
                int is_scored = (era_mode == 2) ? (s >= 1) : 1;
                int do_motor = (is_scored || (era_mode == 1 && s == 0)) ? 1 : 0;
                if (do_motor) {
                    float m_sig_s = (era_mode == 1 && s == 0) ? m_sig_0 : (w_el * adv_tot);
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
            float g_amp = (era_mode == 1) ? fmaxf(fabsf(r_term), fabsf(r_f0)) : fabsf(r_term);
            float tr_ck = 0.0f;
            float eu0 = 0.0f, eu1 = 0.0f, eu2 = 0.0f, eu3 = 0.0f;
            float fck0 = 0.0f, fck1 = 0.0f, fck2 = 0.0f, fck3 = 0.0f;
            for (int s = 0; s < h_steps; ++s) {
                float w_el = powf(elig_gamma, (float)(h_steps - 1 - s));
                float k_val = sh_kn[s][tid];
                float kn_n2 = block_sum_64(k_val * k_val, s_warp);
                tr_ck += w_el * kn_n2;
                int is_scored = (era_mode == 2) ? (s >= 1) : 1;
                if (is_scored || (era_mode == 1 && s == 0)) {
                    float r_fs = (era_mode == 1 && s == 0) ? r_f0 : r_term;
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
            }
            float g_eff = fminf(0.92f, gate_eff * g_amp / fmaxf(1.0f, tr_ck));
            fc0 = fmaxf(-3.5f, fminf(3.5f, 0.96f * fc0 + g_eff * (eta_f_eff * eu0 - fck0)));
            fc1 = fmaxf(-3.5f, fminf(3.5f, 0.96f * fc1 + g_eff * (eta_f_eff * eu1 - fck1)));
            fc2 = fmaxf(-3.5f, fminf(3.5f, 0.96f * fc2 + g_eff * (eta_f_eff * eu2 - fck2)));
            fc3 = fmaxf(-3.5f, fminf(3.5f, 0.96f * fc3 + g_eff * (eta_f_eff * eu3 - fck3)));

            if (use_slow && r_term > 0.50f && d_shufr == nullptr && s_st[2] > 0.45f && s_st[3] > 0.40f && s_st[1] > 0.40f) {
                int s_dist_start = (era_mode == 2) ? 1 : 0;
                for (int s = s_dist_start; s < h_steps; ++s) {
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
    out_gkd[tid] *= inv_v;
    for (int a = 0; a < A_DIM; ++a) out_gwah[a * H_DIM + tid] *= inv_v;
    if (tid < A_DIM) out_gba[tid] *= inv_v;

    d_h[tid] = h;
    d_d[tid] = d_st;
    d_uxrest[tid] = ux_rest;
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

extern "C" __global__ void fused_v5_sleep_eval_batch(
    const float* __restrict__ d_Wloc,
    const float* __restrict__ d_Wcross,
    const long long* __restrict__ d_idxcross,
    const float* __restrict__ d_Uh,
    const float* __restrict__ d_bh,
    const float* __restrict__ d_Wah,
    const float* __restrict__ d_ba,
    const float* __restrict__ d_tau,
    const float* __restrict__ d_kd,
    const float* __restrict__ d_wsd,
    const float* __restrict__ d_gsd,
    const float* __restrict__ d_taud,
    const int* __restrict__ d_pp,
    const int* __restrict__ d_ap,
    const float* __restrict__ d_xstep0,
    const float* __restrict__ d_xstep1cond,
    const float* __restrict__ d_xstep2,
    const float* __restrict__ d_dnoise,
    const float* __restrict__ d_r1scalecond,
    const long long* __restrict__ d_tgt0,
    const long long* __restrict__ d_tgt1cond,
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
    int lives,
    int visits,
    int h_steps,
    int era_mode,
    int s_ticks,
    int delay_ticks,
    float den_scale,
    float elig_gamma,
    int dend_active,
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

    __shared__ float s_ev[8];
    __shared__ float s_warp[2];
    __shared__ float s_red4[A_DIM][2];
    __shared__ float s_x[P_DIM];
    __shared__ int s_pp[P_DIM];
    __shared__ int s_inv_act[A_DIM];
    __shared__ int s_p18;
    __shared__ int s_p19;
    __shared__ float s_slow[A_DIM];
    __shared__ float s_fast[A_DIM];
    __shared__ float s_sp[A_DIM];
    __shared__ float s_eff[A_DIM];
    __shared__ int s_act[3];

    if (tid < P_DIM) {
        int mapped = (d_pp != nullptr) ? d_pp[tid] : tid;
        s_pp[tid] = mapped;
        if (mapped == (P_DIM - 2)) s_p18 = tid;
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
    float kd_i = d_kd[tid];
    float wsd_i = d_wsd[tid];
    float gsd_i = d_gsd[tid];
    float taud_i = d_taud[tid];
    float uh_p18 = d_Uh[tid * P_DIM + s_p18];
    float uh_p19 = d_Uh[tid * P_DIM + s_p19];
    float h = 0.0f;
    float d_st = 0.0f;
    float ux_rest = 0.0f;
    float h_ema = 0.0f;
    float shock_ema = 0.0f;
    float r_ext_prev = 0.0f;

    for (int v = 0; v < visits; ++v) {
        int lv = life * visits + v;
        int gt = d_gaps[lv];
        float ux_gap = uh_p18 + uh_p19 * r_ext_prev;
        for (int tk = 0; tk < gt; ++tk) {
            dual_compartment_step(
                tid, mb, s_h, wloc, wcross, ic, bh_i, tau_i, om_tau_i,
                ux_gap, 0.0f, kd_i, wsd_i, gsd_i, taud_i, den_scale, dend_active,
                s_warp, h, d_st, ux_rest
            );
        }

        for (int s = 0; s < h_steps; ++s) {
            if (s > 0) {
                for (int tk = 0; tk < delay_ticks; ++tk) {
                    if (tid < P_DIM) {
                        int src_p = s_pp[tid];
                        if (src_p < P_EXT) {
                            s_x[tid] = d_dnoise[((lv * 2 + (s - 1)) * delay_ticks + tk) * P_EXT + src_p];
                        } else if (src_p == (P_DIM - 2)) {
                            s_x[tid] = 1.0f;
                        } else {
                            s_x[tid] = 0.0f;
                        }
                    }
                    __syncthreads();
                    float ux_d = 0.0f;
                    for (int p = 0; p < P_DIM; ++p) ux_d += d_Uh[tid * P_DIM + p] * s_x[p];
                    dual_compartment_step(
                        tid, mb, s_h, wloc, wcross, ic, bh_i, tau_i, om_tau_i,
                        ux_d, 0.0f, kd_i, wsd_i, gsd_i, taud_i, den_scale, dend_active,
                        s_warp, h, d_st, ux_rest
                    );
                }
                if (ablate_code == 3) {
                    h = 0.0f;
                    d_st = 0.0f;
                }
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
                dual_compartment_step(
                    tid, mb, s_h, wloc, wcross, ic, bh_i, tau_i, om_tau_i,
                    ux, 0.0f, kd_i, wsd_i, gsd_i, taud_i, den_scale, dend_active,
                    s_warp, h, d_st, ux_rest
                );
            }

            h_ema = (v == 0 && s == 0) ? h : (0.82f * h_ema + 0.18f * h);
            float kn = dev_relu_key_64(h - h_ema, s_warp);
            sh_kn[s][tid] = kn;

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
                s_slow, s_fast, s_inv_act, d_draws[lv * MAX_H + s], 0.0f, s_act, s_sp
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
            if (h_steps >= 2 && era_mode == 1) {
                if (sh_alog[0] == 2) s_ev[5] += 1.0f;
                else if (sh_alog[0] == 3) s_ev[6] += 1.0f;
            }
            float exact = 0.0f;
            float r_term = 0.0f;
            if (era_mode == 1) {
                int t1_v = (int)d_tgt1cond[lv * A_DIM + sh_alog[0]];
                float sc1 = d_r1scalecond[lv * A_DIM + sh_alog[0]];
                int h1_ok = (t1_v >= 0 && sh_alog[1] == t1_v) ? 1 : 0;
                s_ev[2] += (float)h1_ok;
                exact = (sh_alog[0] == 2 && h1_ok == 1) ? 1.0f : 0.0f;
                r_term = (t1_v >= 0) ? (sc1 * (2.0f * (float)h1_ok - 1.0f)) : 0.0f;
            } else if (era_mode == 2) {
                int t1_v = (int)d_tgt1cond[lv * A_DIM + sh_alog[0]];
                int h1_ok = (sh_alog[1] == t1_v) ? 1 : 0;
                s_ev[2] += (float)h1_ok;
                exact = (float)h1_ok;
                r_term = 2.0f * exact - 1.0f;
            } else {
                int hits = (sh_alog[0] == (int)d_tgt0[lv]) ? 1 : 0;
                s_ev[1] += (float)hits;
                if (h_steps >= 2) {
                    int h1_ok = (sh_alog[1] == (int)d_tgt1cond[lv * A_DIM + sh_alog[0]]) ? 1 : 0;
                    s_ev[2] += (float)h1_ok;
                    hits += h1_ok;
                }
                if (h_steps >= 3 && sh_alog[2] == (int)d_tgt2[lv]) hits += 1;
                exact = (hits == h_steps) ? 1.0f : 0.0f;
                float miss_frac = (float)(h_steps - hits) / (float)h_steps;
                r_term = (hits == h_steps) ? 1.0f : -(miss_frac * miss_frac);
            }
            s_ev[0] += exact;
            float om = (float)d_isopp[lv];
            s_ev[3] += exact * om;
            s_ev[4] += om;
            s_ev[7] = r_term;
        }
        __syncthreads();

        float r_term = s_ev[7];
        r_ext_prev = r_term;

        float p_slow_ch = 0.0f;
        int sc_len = (era_mode == 2) ? 1 : h_steps;
        if (era_mode == 2) {
            p_slow_ch = sh_slow_p[1][sh_aphys[1]];
        } else {
            for (int s = 0; s < h_steps; ++s) p_slow_ch += sh_slow_p[s][sh_aphys[s]];
            p_slow_ch /= (float)sc_len;
        }
        float u_v = fminf(1.40f, fmaxf(0.0f, 0.85f - r_term * (2.0f * p_slow_ch - 1.0f)));
        shock_ema = (v == 0) ? u_v : (0.85f * shock_ema + 0.15f * u_v);

        if (fast_active) {
            float gate_eff = fmaxf(0.70f, fminf(1.65f, 0.70f + 1.40f * fmaxf(0.0f, shock_ema - 0.25f)));
            float eta_f_eff = fmaxf(0.50f, fminf(3.20f, 0.50f + 4.50f * fmaxf(0.0f, shock_ema - 0.25f)));
            float sgn_r = (r_term > 0.0f) ? 1.0f : ((r_term < 0.0f) ? -1.0f : 0.0f);
            float tr_ck = 0.0f;
            float eu0 = 0.0f, eu1 = 0.0f, eu2 = 0.0f, eu3 = 0.0f;
            float fck0 = 0.0f, fck1 = 0.0f, fck2 = 0.0f, fck3 = 0.0f;
            for (int s = 0; s < h_steps; ++s) {
                float w_el = powf(elig_gamma, (float)(h_steps - 1 - s));
                float k_val = sh_kn[s][tid];
                float kn_n2 = block_sum_64(k_val * k_val, s_warp);
                tr_ck += w_el * kn_n2;
                int is_scored = (era_mode == 2) ? (s >= 1) : 1;
                if (is_scored || (era_mode == 1 && s == 0)) {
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
    return src.encode("utf-8")


def _get_v5_p1_functions(device: torch.device):
    dev_idx = 0 if device.index is None else int(device.index)
    key = (dev_idx, V4_H_DIM, V4_PORTS)
    cached = _V5_P1_MODULES.get(key)
    if cached is not None:
        return cached
    backend = _get_nvrtc_backend()
    src = _v5_sleep_kernel_source()
    res = backend._compile_and_load(
        dev_idx,
        src,
        b"self_evolving_v5_sleep.cu",
        (b"fused_v5_sleep_train_block", b"fused_v5_sleep_eval_batch"),
    )
    _V5_P1_MODULES[key] = res
    return res


def cuda_v5_sleep_available(device: torch.device | str | None = None) -> bool:
    """Return True if Pillar V5-1 NVRTC kernels compile and load cleanly."""
    if not torch.cuda.is_available():
        return False
    dev = torch.device("cuda" if device is None else device)
    if dev.type != "cuda":
        return False
    try:
        _get_v5_p1_functions(dev)
        return True
    except Exception:
        return False


class FusedV5SleepRunner:
    """Zero-spill NVRTC runner for Pillar V5-1 dual-compartment train & eval."""

    def __init__(self, device: torch.device | str = "cuda") -> None:
        self.device = torch.device(device)
        self.backend = _get_nvrtc_backend()
        _, self.fn_train, self.fn_eval = _get_v5_p1_functions(self.device)
        dev = self.device
        self.out_g_wloc = torch.zeros((V4_N_BLOCKS, V4_BLOCK_SIZE, V4_BLOCK_SIZE), device=dev, dtype=torch.float32)
        self.out_g_wcross = torch.zeros((V4_H_DIM, V4_D_CROSS), device=dev, dtype=torch.float32)
        self.out_g_uh = torch.zeros((V4_H_DIM, V4_PORTS), device=dev, dtype=torch.float32)
        self.out_g_bh = torch.zeros((V4_H_DIM,), device=dev, dtype=torch.float32)
        self.out_g_kd = torch.zeros((V4_H_DIM,), device=dev, dtype=torch.float32)
        self.out_g_wah = torch.zeros((V4_ACTION_DIM, V4_H_DIM), device=dev, dtype=torch.float32)
        self.out_g_ba = torch.zeros((V4_ACTION_DIM,), device=dev, dtype=torch.float32)
        self.out_cov_x = torch.zeros((V4_PORTS, V4_PORTS), device=dev, dtype=torch.float32)
        self.out_cov_h = torch.zeros((V4_H_DIM + 1, V4_H_DIM + 1), device=dev, dtype=torch.float32)
        self.out_cov_h_dec = torch.zeros((V4_H_DIM + 1, V4_H_DIM + 1), device=dev, dtype=torch.float32)
        self.out_stats = torch.zeros((5,), device=dev, dtype=torch.float32)

        self.eval_cap_l = 64
        self.ev_exact = torch.zeros((self.eval_cap_l,), device=dev, dtype=torch.float32)
        self.ev_step0 = torch.zeros((self.eval_cap_l,), device=dev, dtype=torch.float32)
        self.ev_step1 = torch.zeros((self.eval_cap_l,), device=dev, dtype=torch.float32)
        self.ev_opp_hits = torch.zeros((self.eval_cap_l,), device=dev, dtype=torch.float32)
        self.ev_opp_cnt = torch.zeros((self.eval_cap_l,), device=dev, dtype=torch.float32)
        self.ev_probe_cnt = torch.zeros((self.eval_cap_l,), device=dev, dtype=torch.float32)
        self.ev_tv_cnt = torch.zeros((self.eval_cap_l,), device=dev, dtype=torch.float32)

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
        x_step0: torch.Tensor,
        x_step1_cond: torch.Tensor,
        x_step2: torch.Tensor,
        delay_noise: torch.Tensor,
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
        era_mode: int,
        port_perm: torch.Tensor | None = None,
        action_perm: torch.Tensor | None = None,
        s_ticks: int = 2,
        delay_ticks: int = 4,
        sigma_eff: float = 0.14,
        curiosity_mode: str = "temporal_lp",
        use_dendrite: bool = True,
        use_slow: bool = True,
        use_fast: bool = True,
        elig_gamma: float = 0.93,
    ) -> dict[str, torch.Tensor]:
        if curiosity_mode not in ("temporal_lp", "var_curiosity", "none"):
            raise ValueError(f"Unsupported curiosity_mode {curiosity_mode!r}")
        cur_code = 1 if curiosity_mode == "temporal_lp" else (2 if curiosity_mode == "var_curiosity" else 0)
        dev = self.device
        v_n = int(tgt0.shape[0])

        # Hold explicit Python refs to all temporary contiguous tensors until `_launch` completes
        perm_p = port_perm.to(device=dev, dtype=torch.int32).contiguous() if port_perm is not None else None
        perm_a = action_perm.to(device=dev, dtype=torch.int32).contiguous() if action_perm is not None else None
        wloc_c = params["W_loc"].contiguous()
        wcross_c = params["W_cross"].contiguous()
        idxcross_c = params["idx_cross"].to(dtype=torch.long).contiguous()
        uh_c = params["U_h"].contiguous()
        bh_c = params["b_h"].contiguous()
        wah_c = params["W_ah"].contiguous()
        ba_c = params["b_a"].contiguous()
        tau_c = params["tau_h"].contiguous()
        kd_c = params["kappa_d"].contiguous()
        wsd_c = params["w_sd"].contiguous()
        gsd_c = params["g_scale_d"].contiguous()
        taud_c = params["tau_d"].contiguous()

        den_scale = max(0.25, float(torch.sqrt((uh_c * uh_c).sum() / float(V4_H_DIM)).item()))
        xs0_c = x_step0.contiguous()
        xs1_c = x_step1_cond.contiguous()
        xs2_c = x_step2.contiguous()
        dnoise_c = delay_noise.contiguous()
        r0_c = r0_cond.contiguous()
        tgt0_c = tgt0.to(dtype=torch.long).contiguous()
        tgt1_c = tgt1_cond.to(dtype=torch.long).contiguous()
        r1sc_c = r1_scale_cond.contiguous()
        tgt2_c = tgt2.to(dtype=torch.long).contiguous()
        gaps_c = gap_ticks.to(dtype=torch.int32).contiguous()
        draws_c = draws.contiguous()
        shufr_c = shuf_r.contiguous() if shuf_r is not None else None
        xi_c = xi.contiguous() if xi is not None else None

        c_args = [
            ctypes.c_uint64(wloc_c.data_ptr()),
            ctypes.c_uint64(wcross_c.data_ptr()),
            ctypes.c_uint64(idxcross_c.data_ptr()),
            ctypes.c_uint64(uh_c.data_ptr()),
            ctypes.c_uint64(bh_c.data_ptr()),
            ctypes.c_uint64(wah_c.data_ptr()),
            ctypes.c_uint64(ba_c.data_ptr()),
            ctypes.c_uint64(tau_c.data_ptr()),
            ctypes.c_uint64(kd_c.data_ptr()),
            ctypes.c_uint64(wsd_c.data_ptr()),
            ctypes.c_uint64(gsd_c.data_ptr()),
            ctypes.c_uint64(taud_c.data_ptr()),
            ctypes.c_uint64(state["h"].data_ptr()),
            ctypes.c_uint64(state["d"].data_ptr()),
            ctypes.c_uint64(state["ux_rest"].data_ptr()),
            ctypes.c_uint64(state["h_ema"].data_ptr()),
            ctypes.c_uint64(state["F"].data_ptr()),
            ctypes.c_uint64(state["W_pred"].data_ptr()),
            ctypes.c_uint64(state["mean_x"].data_ptr()),
            ctypes.c_uint64(state["mean_y"].data_ptr()),
            ctypes.c_uint64(state["mse_slow"].data_ptr()),
            ctypes.c_uint64(state["mse_fast"].data_ptr()),
            ctypes.c_uint64(state["cnt_a"].data_ptr()),
            ctypes.c_uint64(state["scalars"].data_ptr()),
            ctypes.c_uint64(state["r_prev"].data_ptr()),
            ctypes.c_uint64(state["init_flag"].data_ptr()),
            ctypes.c_uint64(xs0_c.data_ptr()),
            ctypes.c_uint64(xs1_c.data_ptr()),
            ctypes.c_uint64(xs2_c.data_ptr()),
            ctypes.c_uint64(dnoise_c.data_ptr()),
            ctypes.c_uint64(r0_c.data_ptr()),
            ctypes.c_uint64(tgt0_c.data_ptr()),
            ctypes.c_uint64(tgt1_c.data_ptr()),
            ctypes.c_uint64(r1sc_c.data_ptr()),
            ctypes.c_uint64(tgt2_c.data_ptr()),
            ctypes.c_uint64(gaps_c.data_ptr()),
            ctypes.c_uint64(draws_c.data_ptr()),
            ctypes.c_uint64(shufr_c.data_ptr() if shufr_c is not None else 0),
            ctypes.c_uint64(xi_c.data_ptr() if xi_c is not None else 0),
            ctypes.c_uint64(perm_p.data_ptr() if perm_p is not None else 0),
            ctypes.c_uint64(perm_a.data_ptr() if perm_a is not None else 0),
            ctypes.c_uint64(self.out_g_wloc.data_ptr()),
            ctypes.c_uint64(self.out_g_wcross.data_ptr()),
            ctypes.c_uint64(self.out_g_uh.data_ptr()),
            ctypes.c_uint64(self.out_g_bh.data_ptr()),
            ctypes.c_uint64(self.out_g_kd.data_ptr()),
            ctypes.c_uint64(self.out_g_wah.data_ptr()),
            ctypes.c_uint64(self.out_g_ba.data_ptr()),
            ctypes.c_uint64(self.out_cov_x.data_ptr()),
            ctypes.c_uint64(self.out_cov_h.data_ptr()),
            ctypes.c_uint64(self.out_cov_h_dec.data_ptr()),
            ctypes.c_uint64(self.out_stats.data_ptr()),
            ctypes.c_int(v_n),
            ctypes.c_int(int(h_steps)),
            ctypes.c_int(int(era_mode)),
            ctypes.c_int(int(s_ticks)),
            ctypes.c_int(int(delay_ticks)),
            ctypes.c_float(float(den_scale)),
            ctypes.c_float(float(sigma_eff)),
            ctypes.c_float(float(elig_gamma)),
            ctypes.c_float(3.20),
            ctypes.c_int(cur_code),
            ctypes.c_int(1 if use_dendrite else 0),
            ctypes.c_int(1 if use_slow else 0),
            ctypes.c_int(1 if use_fast else 0),
        ]
        _launch(self.backend, self.fn_train, (1, 1, 1), (V4_H_DIM, 1, 1), c_args, dev)

        return {
            "g_W_loc": self.out_g_wloc.clone(),
            "g_W_cross": self.out_g_wcross.clone(),
            "g_U_h": self.out_g_uh.clone(),
            "g_b_h": self.out_g_bh.clone(),
            "g_kappa_d": self.out_g_kd.clone(),
            "g_W_ah": self.out_g_wah.clone(),
            "g_b_a": self.out_g_ba.clone(),
            "cov_x": self.out_cov_x.clone(),
            "cov_h": self.out_cov_h.clone(),
            "cov_h_dec": self.out_cov_h_dec.clone(),
            "ep_hits": self.out_stats[0].clone(),
            "ep_slow_r": self.out_stats[1].clone(),
            "ep_ext_r": self.out_stats[2].clone(),
            "ep_probe": self.out_stats[3].clone(),
            "ep_tv": self.out_stats[4].clone(),
        }

    @torch.no_grad()
    def eval_batch(
        self,
        params: dict[str, torch.Tensor],
        *,
        x_step0: torch.Tensor,
        x_step1_cond: torch.Tensor,
        x_step2: torch.Tensor,
        delay_noise: torch.Tensor,
        r1_scale_cond: torch.Tensor,
        tgt0: torch.Tensor,
        tgt1_cond: torch.Tensor,
        tgt2: torch.Tensor,
        is_opp: torch.Tensor,
        gap_ticks: torch.Tensor,
        draws: torch.Tensor,
        h_steps: int,
        era_mode: int,
        port_perm: torch.Tensor | None = None,
        action_perm: torch.Tensor | None = None,
        s_ticks: int = 2,
        delay_ticks: int = 4,
        elig_gamma: float = 0.93,
        use_dendrite: bool = True,
        use_fast: bool = True,
        ablate: str | None = None,
        ctx_step_id: torch.Tensor | None = None,
    ) -> dict[str, float]:
        del ctx_step_id
        if ablate not in (None, "zero_F", "zero_d", "zero_d_step"):
            raise ValueError(f"Unsupported ablation {ablate!r}")
        dev = self.device
        lives, visits = int(tgt0.shape[0]), int(tgt0.shape[1])
        if lives > self.eval_cap_l:
            self.eval_cap_l = lives
            self.ev_exact = torch.zeros((lives,), device=dev, dtype=torch.float32)
            self.ev_step0 = torch.zeros((lives,), device=dev, dtype=torch.float32)
            self.ev_step1 = torch.zeros((lives,), device=dev, dtype=torch.float32)
            self.ev_opp_hits = torch.zeros((lives,), device=dev, dtype=torch.float32)
            self.ev_opp_cnt = torch.zeros((lives,), device=dev, dtype=torch.float32)
            self.ev_probe_cnt = torch.zeros((lives,), device=dev, dtype=torch.float32)
            self.ev_tv_cnt = torch.zeros((lives,), device=dev, dtype=torch.float32)

        self.ev_exact[:lives].zero_()
        self.ev_step0[:lives].zero_()
        self.ev_step1[:lives].zero_()
        self.ev_opp_hits[:lives].zero_()
        self.ev_opp_cnt[:lives].zero_()
        self.ev_probe_cnt[:lives].zero_()
        self.ev_tv_cnt[:lives].zero_()

        ablate_map = {None: 0, "zero_F": 1, "zero_d": 2, "zero_d_step": 3}
        ablate_code = ablate_map[ablate]
        fast_active = 1 if (use_fast and ablate != "zero_F") else 0
        dend_active = 1 if (use_dendrite and ablate != "zero_d") else 0

        perm_p = port_perm.to(device=dev, dtype=torch.int32).contiguous() if port_perm is not None else None
        perm_a = action_perm.to(device=dev, dtype=torch.int32).contiguous() if action_perm is not None else None
        wloc_c = params["W_loc"].contiguous()
        wcross_c = params["W_cross"].contiguous()
        idxcross_c = params["idx_cross"].to(dtype=torch.long).contiguous()
        uh_c = params["U_h"].contiguous()
        bh_c = params["b_h"].contiguous()
        wah_c = params["W_ah"].contiguous()
        ba_c = params["b_a"].contiguous()
        tau_c = params["tau_h"].contiguous()
        kd_c = params["kappa_d"].contiguous()
        wsd_c = params["w_sd"].contiguous()
        gsd_c = params["g_scale_d"].contiguous()
        taud_c = params["tau_d"].contiguous()

        den_scale = max(0.25, float(torch.sqrt((uh_c * uh_c).sum() / float(V4_H_DIM)).item()))
        xs0_c = x_step0.contiguous()
        xs1_c = x_step1_cond.contiguous()
        xs2_c = x_step2.contiguous()
        dnoise_c = delay_noise.contiguous()
        r1sc_c = r1_scale_cond.contiguous()
        tgt0_c = tgt0.to(dtype=torch.long).contiguous()
        tgt1_c = tgt1_cond.to(dtype=torch.long).contiguous()
        tgt2_c = tgt2.to(dtype=torch.long).contiguous()
        isopp_c = is_opp.to(dtype=torch.int32).contiguous()
        gaps_c = gap_ticks.to(dtype=torch.int32).contiguous()
        draws_c = draws.contiguous()

        c_args = [
            ctypes.c_uint64(wloc_c.data_ptr()),
            ctypes.c_uint64(wcross_c.data_ptr()),
            ctypes.c_uint64(idxcross_c.data_ptr()),
            ctypes.c_uint64(uh_c.data_ptr()),
            ctypes.c_uint64(bh_c.data_ptr()),
            ctypes.c_uint64(wah_c.data_ptr()),
            ctypes.c_uint64(ba_c.data_ptr()),
            ctypes.c_uint64(tau_c.data_ptr()),
            ctypes.c_uint64(kd_c.data_ptr()),
            ctypes.c_uint64(wsd_c.data_ptr()),
            ctypes.c_uint64(gsd_c.data_ptr()),
            ctypes.c_uint64(taud_c.data_ptr()),
            ctypes.c_uint64(perm_p.data_ptr() if perm_p is not None else 0),
            ctypes.c_uint64(perm_a.data_ptr() if perm_a is not None else 0),
            ctypes.c_uint64(xs0_c.data_ptr()),
            ctypes.c_uint64(xs1_c.data_ptr()),
            ctypes.c_uint64(xs2_c.data_ptr()),
            ctypes.c_uint64(dnoise_c.data_ptr()),
            ctypes.c_uint64(r1sc_c.data_ptr()),
            ctypes.c_uint64(tgt0_c.data_ptr()),
            ctypes.c_uint64(tgt1_c.data_ptr()),
            ctypes.c_uint64(tgt2_c.data_ptr()),
            ctypes.c_uint64(isopp_c.data_ptr()),
            ctypes.c_uint64(gaps_c.data_ptr()),
            ctypes.c_uint64(draws_c.data_ptr()),
            ctypes.c_uint64(self.ev_exact.data_ptr()),
            ctypes.c_uint64(self.ev_step0.data_ptr()),
            ctypes.c_uint64(self.ev_step1.data_ptr()),
            ctypes.c_uint64(self.ev_opp_hits.data_ptr()),
            ctypes.c_uint64(self.ev_opp_cnt.data_ptr()),
            ctypes.c_uint64(self.ev_probe_cnt.data_ptr()),
            ctypes.c_uint64(self.ev_tv_cnt.data_ptr()),
            ctypes.c_int(lives),
            ctypes.c_int(visits),
            ctypes.c_int(int(h_steps)),
            ctypes.c_int(int(era_mode)),
            ctypes.c_int(int(s_ticks)),
            ctypes.c_int(int(delay_ticks)),
            ctypes.c_float(float(den_scale)),
            ctypes.c_float(float(elig_gamma)),
            ctypes.c_int(dend_active),
            ctypes.c_int(fast_active),
            ctypes.c_int(ablate_code),
        ]
        _launch(self.backend, self.fn_eval, (lives, 1, 1), (V4_H_DIM, 1, 1), c_args, dev)

        denom = float(lives * visits)
        return {
            "exact_acc": float(self.ev_exact[:lives].sum().item()) / denom,
            "step0_acc": float(self.ev_step0[:lives].sum().item()) / denom,
            "step1_acc": (float(self.ev_step1[:lives].sum().item()) / denom) if int(h_steps) >= 2 else 0.0,
            "opp_acc": float(self.ev_opp_hits[:lives].sum().item()) / max(1.0, float(self.ev_opp_cnt[:lives].sum().item())),
            "probe_rate": (float(self.ev_probe_cnt[:lives].sum().item()) / denom) if int(era_mode) == 1 else 0.0,
            "tv_rate": (float(self.ev_tv_cnt[:lives].sum().item()) / denom) if int(era_mode) == 1 else 0.0,
        }
