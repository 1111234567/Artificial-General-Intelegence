"""Zero-spill NVRTC kernels and GPU runners for Wave v3 Pillar 1 (modular vs dense 10-era scalability)."""

from __future__ import annotations

import ctypes
import torch

from .nvrtc_runtime import _get_nvrtc_backend, _launch, _unpack_cached

def _modular_multi_era_kernel_source(
    n_blocks: int,
    ports_dim: int = 24,
    d_cross: int = 8,
    key_is_relu: int = 1,
    plastic: int = 1,
    dopamine_gated: int = 1,
) -> bytes:
    if n_blocks not in (2, 4, 8):
        raise ValueError(f"n_blocks must be 2, 4, or 8, got {n_blocks}")
    if not 8 <= ports_dim <= 32:
        raise ValueError(f"ports_dim must satisfy 8 <= ports_dim <= 32, got {ports_dim}")
    if not 0 <= d_cross <= 16:
        raise ValueError(f"d_cross must satisfy 0 <= d_cross <= 16, got {d_cross}")

    n_dim = int(n_blocks) * 16
    p_ext = int(ports_dim) - 2
    header = f"""
#define BLOCK_SIZE 16
#define N_BLOCKS {int(n_blocks)}
#define N_DIM {n_dim}
#define PORTS_DIM {int(ports_dim)}
#define P_EXT {p_ext}
#define D_CROSS {int(d_cross)}
#define KEY_IS_RELU {int(key_is_relu)}
#define PLASTIC {int(plastic)}
#define DOPAMINE_GATED {int(dopamine_gated)}
#define EPS_VAL 1e-4f
#define LOGIT_CAP_VAL 6.0f
#define EXP_CLAMP_EPS 1e-12f

__device__ __forceinline__ float dev_sigmoid(float x) {{
    return 1.0f / (1.0f + expf(-x));
}}

__device__ __forceinline__ float subwarp_sum16(unsigned int half_mask, float v) {{
    v += __shfl_xor_sync(half_mask, v, 8, 32);
    v += __shfl_xor_sync(half_mask, v, 4, 32);
    v += __shfl_xor_sync(half_mask, v, 2, 32);
    v += __shfl_xor_sync(half_mask, v, 1, 32);
    return v;
}}
"""

    kernel = r"""
extern "C" __global__ void fused_modular_multi_era_rollout(
    const float* __restrict__ w_loc,        // (K, B, 16, 16)
    const float* __restrict__ w_cross,      // (K, N, D_CROSS)
    const int*   __restrict__ idx_cross,    // (K, N, D_CROSS)
    const float* __restrict__ u_eff,        // (K, N, PORTS_DIM)
    const float* __restrict__ b,            // (K, N)
    const float* __restrict__ tau,          // (K, N)
    const float* __restrict__ lam,          // (K, N)
    const float* __restrict__ alpha,        // (K, N)
    const float* __restrict__ eta,          // (K,)
    const float* __restrict__ gain,         // (K,)
    const float* __restrict__ nm,           // (K, N)
    const float* __restrict__ block_mask,   // (K, B)
    const float* __restrict__ w_gate_h,     // (K, N)
    const float* __restrict__ w_gate_x,     // (K, PORTS_DIM)
    const float* __restrict__ b_gate,       // (K,)
    const float* __restrict__ w_mod_h,      // (K, N)
    const float* __restrict__ w_mod_x,      // (K, PORTS_DIM)
    const float* __restrict__ b_mod,        // (K,)
    const int*   __restrict__ port_perm,    // (PORTS_DIM,) or nullptr
    const float* __restrict__ cue_bank,     // (2, P_EXT)
    const float* __restrict__ action_echo,  // (2, P_EXT)
    const int*   __restrict__ cues_idx,     // (L, V)
    const int*   __restrict__ best,         // (L, V, 2)
    const int*   __restrict__ dist_dir,     // (L, V)
    const float* __restrict__ draws,        // (L, V)
    const float* __restrict__ rand_payoff,  // (L, V)
    float*       __restrict__ out_mean_reward, // (K,)
    float*       __restrict__ out_h_abs,       // (N,) or nullptr
    float*       __restrict__ out_x_abs,       // (PORTS_DIM,) or nullptr
    float*       __restrict__ out_opp_stats,   // (2,)
    float*       __restrict__ out_core_stats,  // (3,)
    float*       __restrict__ out_cov_x,       // (PORTS_DIM, PORTS_DIM) or nullptr
    float*       __restrict__ out_cov_h_blocks,// (B, 17, 17) or nullptr
    float*       __restrict__ out_var_h,       // (N,) or nullptr
    float dist_scale, float use_shuffled, int L, int V, int return_core_activity, int collect_stats, int ablate_mode
) {
    int l = blockIdx.x;
    int k = blockIdx.y;
    if (l >= L) return;

    int i = threadIdx.x;
    int m = i >> 4;
    int lane = i & 15;
    unsigned int half_mask = (i & 16) ? 0xFFFF0000u : 0x0000FFFFu;

    __shared__ float sH[N_DIM];
    __shared__ int   sPerm[PORTS_DIM];
    __shared__ float sCueRaw[2][P_EXT];
    __shared__ float sEchoRaw[2][P_EXT];
    __shared__ float sTmpX[PORTS_DIM];
    __shared__ float sXAbs[PORTS_DIM];
    __shared__ float sCovX[PORTS_DIM][PORTS_DIM];
    __shared__ float sCovH[N_BLOCKS][17][17];
    __shared__ float sBlockMask[N_BLOCKS];
    __shared__ float sModLogit[N_BLOCKS];
    __shared__ float sModStats[N_BLOCKS];
    __shared__ int   sDoor;
    __shared__ float sPaidObs;
    __shared__ int   sPaidPos;
    __shared__ float s_gain;
#if PLASTIC
    __shared__ float s_eta;
    __shared__ float s_bgate;
#endif
#if PLASTIC && DOPAMINE_GATED
    __shared__ float sNmEff[N_BLOCKS][2];
    __shared__ float sGammaE[N_BLOCKS][2];
#endif
#if PLASTIC && !DOPAMINE_GATED
    __shared__ float sKey[N_BLOCKS][16];
    __shared__ float s_bmod;
    __shared__ float sCueGx[2];
    __shared__ float sCueMx[2];
    __shared__ float sEchoGx[2];
    __shared__ float sEchoMx[2];
    __shared__ float sTasteGx[2];
    __shared__ float sTasteMx[2];
#endif

    if (i < PORTS_DIM) {
        sPerm[i] = port_perm ? port_perm[i] : i;
        sXAbs[i] = 0.0f;
        for (int q = 0; q < PORTS_DIM; ++q) sCovX[i][q] = 0.0f;
    }
    for (int idx = i; idx < 2 * P_EXT; idx += N_DIM) {
        int r = idx / P_EXT;
        int p = idx % P_EXT;
        sCueRaw[r][p] = cue_bank[idx];
        sEchoRaw[r][p] = action_echo[idx];
    }
    if (i < N_BLOCKS) {
        sBlockMask[i] = block_mask[k * N_BLOCKS + i];
    }
    if (return_core_activity && k == 0 && out_cov_h_blocks) {
        for (int idx = i; idx < N_BLOCKS * 289; idx += N_DIM) {
            int mb = idx / 289;
            int rem = idx % 289;
            sCovH[mb][rem / 17][rem % 17] = 0.0f;
        }
    }
    if (i == 0) {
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

    // Load U row once into 6 registers using port permutation mapping
    float ux_cue0 = 0.0f, ux_cue1 = 0.0f, ux_echo0 = 0.0f, ux_echo1 = 0.0f, ux_taste0 = 0.0f, ux_taste1 = 0.0f;
    int u_base = (k * N_DIM + i) * PORTS_DIM;
    float my_nm = nm[k * N_DIM + i];
    for (int q = 0; q < PORTS_DIM; ++q) {
        float u_val = u_eff[u_base + q];
        int raw_p = sPerm[q];
        if (raw_p < P_EXT) {
            ux_cue0 = fmaf(u_val, sCueRaw[0][raw_p], ux_cue0);
            ux_cue1 = fmaf(u_val, sCueRaw[1][raw_p], ux_cue1);
            ux_echo0 = fmaf(u_val, sEchoRaw[0][raw_p], ux_echo0);
            ux_echo1 = fmaf(u_val, sEchoRaw[1][raw_p], ux_echo1);
        } else if (raw_p == P_EXT) {
            ux_taste1 = u_val;
        } else {
            ux_taste0 = u_val;
        }
    }

#if PLASTIC && !DOPAMINE_GATED
    if (i < 2) {
        int c = i;
        float cg = 0.0f, cm = 0.0f, eg = 0.0f, em = 0.0f;
        float tg0 = 0.0f, tg1 = 0.0f, tm0 = 0.0f, tm1 = 0.0f;
        for (int q = 0; q < PORTS_DIM; ++q) {
            float gxv = w_gate_x[k * PORTS_DIM + q];
            float mxv = w_mod_x[k * PORTS_DIM + q];
            int raw_p = sPerm[q];
            if (raw_p < P_EXT) {
                cg = fmaf(gxv, sCueRaw[c][raw_p], cg);
                cm = fmaf(mxv, sCueRaw[c][raw_p], cm);
                eg = fmaf(gxv, sEchoRaw[c][raw_p], eg);
                em = fmaf(mxv, sEchoRaw[c][raw_p], em);
            } else if (raw_p == P_EXT) {
                tg1 = gxv; tm1 = mxv;
            } else {
                tg0 = gxv; tm0 = mxv;
            }
        }
        sCueGx[c] = cg; sCueMx[c] = cm;
        sEchoGx[c] = eg; sEchoMx[c] = em;
        if (c == 0) {
            sTasteGx[0] = tg0; sTasteGx[1] = tg1;
            sTasteMx[0] = tm0; sTasteMx[1] = tm1;
        }
    }
#endif

    // Register-resident intra-block weights (16) and sparse cross-block bridges (D_CROSS)
    float wl[16];
    int wl_base = ((k * N_BLOCKS + m) * 16 + lane) * 16;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        wl[j] = w_loc[wl_base + j];
    }
    float wc[D_CROSS > 0 ? D_CROSS : 1];
    int   ic[D_CROSS > 0 ? D_CROSS : 1];
    int c_base = (k * N_DIM + i) * D_CROSS;
    #pragma unroll
    for (int d = 0; d < D_CROSS; ++d) {
        wc[d] = w_cross[c_base + d];
        ic[d] = idx_cross[c_base + d];
    }

    int ki = k * N_DIM + i;
    float my_b = b[ki];
    float my_tau = tau[ki];
    float my_om_tau = 1.0f - my_tau;
    float my_lam = lam[ki];
    float my_om_lam = 1.0f - my_lam;
    float my_alpha = alpha[ki];
    float my_bmask = sBlockMask[m];

#if PLASTIC
    float my_wgh = w_gate_h[ki];
#endif
#if PLASTIC && DOPAMINE_GATED
    if (lane < 2) {
        sNmEff[m][lane] = my_nm;
        sGammaE[m][lane] = 0.5f + 0.49f * my_alpha;
    }
#elif PLASTIC && !DOPAMINE_GATED
    float my_om_alpha = 1.0f - my_alpha;
    float my_wmh = w_mod_h[ki];
#endif
    __syncthreads();

    float h = 0.0f;
#if PLASTIC && DOPAMINE_GATED
    float h_bar = 0.0f, ke = 0.0f;
    float f_act0 = 0.0f, f_act1 = 0.0f;
    float ep_val0 = 0.0f, ep_val1 = 0.0f;
#elif PLASTIC && !DOPAMINE_GATED
    float h_bar = 0.0f;
    float frow[16];
    #pragma unroll
    for (int j = 0; j < 16; ++j) frow[j] = 0.0f;
#endif

    float l_paid_sum = 0.0f, l_h_abs = 0.0f, l_var_h = 0.0f;
    float l_opp_hits = 0.0f, l_opp_cnt = 0.0f;
    float l_g_sum = 0.0f, l_msq_sum = 0.0f;
    float act_block_cnt = 0.0f;
    for (int mb = 0; mb < N_BLOCKS; ++mb) act_block_cnt += sBlockMask[mb];
    act_block_cnt = fmaxf(act_block_cnt, 1.0f);

    for (int visit = 0; visit < V; ++visit) {
        if (ablate_mode == 2) {
            h = 0.0f;
#if PLASTIC
            h_bar = 0.0f;
#endif
        }
        int lv = l * V + visit;
        int c_idx = cues_idx[lv];
        int d_dir = dist_dir[lv];

        float ux_p = ((c_idx == 0) ? ux_cue0 : ux_cue1) + dist_scale * ((d_dir == 0) ? ux_echo0 : ux_echo1);
#if PLASTIC && !DOPAMINE_GATED
        float gx_p = sCueGx[c_idx] + dist_scale * sEchoGx[d_dir];
        float mx_p = sCueMx[c_idx] + dist_scale * sEchoMx[d_dir];
        float gp_acc = 0.0f, mp_acc = 0.0f;
#endif

        if (return_core_activity && k == 0) {
            if (i < PORTS_DIM) {
                int raw_q = sPerm[i];
                sTmpX[i] = (raw_q < P_EXT) ? (sCueRaw[c_idx][raw_q] + dist_scale * sEchoRaw[d_dir][raw_q]) : 0.0f;
            }
            __syncthreads();
            if (i < PORTS_DIM) {
                float xp = sTmpX[i];
                sXAbs[i] += 2.0f * fabsf(xp);
                if (out_cov_x) {
                    for (int q = 0; q < PORTS_DIM; ++q) {
                        sCovX[i][q] += 2.0f * xp * sTmpX[q];
                    }
                }
            }
            __syncthreads();
        }

        // 8-tick prompt phase (2 cue ticks + 6 silent delay ticks)
        for (int tp = 0; tp < 8; ++tp) {
            sH[i] = h;
            __syncthreads();

            if (return_core_activity && k == 0) {
                l_var_h += h * h;
                if (out_cov_h_blocks) {
                    #pragma unroll
                    for (int j = 0; j < 16; ++j) {
                        sCovH[m][lane][j] += h * sH[m * 16 + j];
                    }
                    sCovH[m][lane][16] += h;
                    sCovH[m][16][lane] += h;
                    if (lane == 0) sCovH[m][16][16] += 1.0f;
                }
            }

            float wh_loc = 0.0f;
            int m_off = m * 16;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                wh_loc = fmaf(wl[j], sH[m_off + j], wh_loc);
            }
            float wh_cross = 0.0f;
            #pragma unroll
            for (int d = 0; d < D_CROSS; ++d) {
                wh_cross = fmaf(wc[d], sH[ic[d]], wh_cross);
            }

            float fast_cur = 0.0f;
#if PLASTIC && DOPAMINE_GATED
            if (ablate_mode != 1) {
                float a = KEY_IS_RELU ? fmaxf(h, 0.0f) : h;
                float nsq = subwarp_sum16(half_mask, a * a);
                float inv = rsqrtf(nsq + EPS_VAL);
                float fc0 = subwarp_sum16(half_mask, f_act0 * a) * inv;
                float fc1 = subwarp_sum16(half_mask, f_act1 * a) * inv;
                fast_cur = (lane == 0) ? fc0 : ((lane == 1) ? fc1 : 0.0f);
            }
#elif PLASTIC && !DOPAMINE_GATED
            float a = KEY_IS_RELU ? fmaxf(h, 0.0f) : h;
            float nsq = subwarp_sum16(half_mask, a * a);
            float inv = rsqrtf(nsq + EPS_VAL);
            sKey[m][lane] = a * inv;
            __syncthreads();
            float comp_c = sqrtf(nsq + EXP_CLAMP_EPS) * inv;
            if (ablate_mode != 1) {
                float fc = 0.0f;
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    fc = fmaf(frow[j], sKey[m][j], fc);
                }
                fast_cur = fc;
            }
#endif

            float ux = (tp < 2) ? ux_p : 0.0f;
            float pre_act = wh_loc + wh_cross + fast_cur + ux + my_b;
            h = (my_om_tau * h + my_tau * tanhf(pre_act)) * my_nm;
#if PLASTIC && DOPAMINE_GATED
            h_bar = (my_lam * h_bar + my_om_lam * h) * my_nm;
#elif PLASTIC && !DOPAMINE_GATED
            h_bar = (my_lam * h_bar + my_om_lam * h) * my_nm;
            if (ablate_mode != 1) {
                float gx = (tp < 2) ? gx_p : 0.0f;
                float mx = (tp < 2) ? mx_p : 0.0f;
                float gh_dot = subwarp_sum16(half_mask, h * my_wgh);
                float mh_dot = subwarp_sum16(half_mask, h * my_wmh);
                float gate = dev_sigmoid(gh_dot + gx + s_bgate) * my_bmask;
                float mod = tanhf(mh_dot + mx + s_bmod) * my_bmask;
                float post = my_alpha * h + my_om_alpha * h_bar;
                float err = gate * (comp_c * s_eta * mod * post - fast_cur);
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    frow[j] = fmaf(err, sKey[m][j], frow[j]);
                }
                if (collect_stats && k == 0 && lane == 0) {
                    gp_acc += gate;
                    mp_acc += mod * mod;
                }
            }
#endif
        }

        if (return_core_activity && k == 0) {
            l_h_abs += fabsf(h);
        }

        // Additive zero-disruption modular motor readout across active blocks
        float h1_local = __shfl_sync(half_mask, h, (i & 16) + 1, 32);
        if (lane == 0) {
            sModLogit[m] = (h1_local - h) * my_bmask;
        }
        __syncthreads();

        if (i == 0) {
            float raw_d = 0.0f;
            for (int mb = 0; mb < N_BLOCKS; ++mb) raw_d += sModLogit[mb];
            float logit = LOGIT_CAP_VAL * tanhf((s_gain * raw_d) / LOGIT_CAP_VAL);
            float p_right = dev_sigmoid(logit);
            int door = (draws[lv] < p_right) ? 1 : 0;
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
            sDoor = door;
            sPaidObs = paid_obs;
            sPaidPos = (paid_obs > 0.0f) ? 1 : 0;
        }
        __syncthreads();

        int door = sDoor;
        float paid_obs = sPaidObs;
        int paid_pos = sPaidPos;

#if PLASTIC && DOPAMINE_GATED
        if (ablate_mode != 1) {
            float ahb = KEY_IS_RELU ? fmaxf(h_bar, 0.0f) : h_bar;
            float hb_nsq = subwarp_sum16(half_mask, ahb * ahb);
            ke = ahb * rsqrtf(hb_nsq + EPS_VAL);
            float sgn = 2.0f * (float)door - 1.0f;
            ep_val0 = -sgn * sNmEff[m][0];
            ep_val1 =  sgn * sNmEff[m][1];
        }
#endif

        if (return_core_activity && k == 0) {
            if (i < PORTS_DIM) {
                int raw_q = sPerm[i];
                sTmpX[i] = (raw_q < P_EXT) ? sEchoRaw[door][raw_q] : 0.0f;
            }
            __syncthreads();
            if (i < PORTS_DIM) {
                float xe = sTmpX[i];
                sXAbs[i] += 2.0f * fabsf(xe);
                if (out_cov_x) {
                    for (int q = 0; q < PORTS_DIM; ++q) {
                        sCovX[i][q] += 2.0f * xe * sTmpX[q];
                    }
                }
                int raw_taste = paid_pos ? P_EXT : (P_EXT + 1);
                if (sPerm[i] == raw_taste) {
                    sXAbs[i] += 2.0f;
                    if (out_cov_x) sCovX[i][i] += 2.0f;
                }
            }
            __syncthreads();
        }

        float ux_e = (door == 0) ? ux_echo0 : ux_echo1;
        float ux_t = (paid_pos == 0) ? ux_taste0 : ux_taste1;
#if PLASTIC && !DOPAMINE_GATED
        float gx_e = sEchoGx[door], mx_e = sEchoMx[door];
        float gx_t = sTasteGx[paid_pos], mx_t = sTasteMx[paid_pos];
#endif
#if PLASTIC
        float gf_acc = 0.0f, mf_acc = 0.0f, r_den = 0.0f;
#endif

        // 6-tick feedback phase (2 echo + 2 dopamine taste + 2 silent settle)
        for (int tf = 0; tf < 6; ++tf) {
            sH[i] = h;
            __syncthreads();

            if (return_core_activity && k == 0) {
                l_var_h += h * h;
                if (out_cov_h_blocks) {
                    #pragma unroll
                    for (int j = 0; j < 16; ++j) {
                        sCovH[m][lane][j] += h * sH[m * 16 + j];
                    }
                    sCovH[m][lane][16] += h;
                    sCovH[m][16][lane] += h;
                    if (lane == 0) sCovH[m][16][16] += 1.0f;
                }
            }

            float wh_loc = 0.0f;
            int m_off = m * 16;
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                wh_loc = fmaf(wl[j], sH[m_off + j], wh_loc);
            }
            float wh_cross = 0.0f;
            #pragma unroll
            for (int d = 0; d < D_CROSS; ++d) {
                wh_cross = fmaf(wc[d], sH[ic[d]], wh_cross);
            }

            float fast_cur = 0.0f;
#if PLASTIC && DOPAMINE_GATED
            if (ablate_mode != 1) {
                float a = KEY_IS_RELU ? fmaxf(h, 0.0f) : h;
                float nsq = subwarp_sum16(half_mask, a * a);
                float inv = rsqrtf(nsq + EPS_VAL);
                float fc0 = subwarp_sum16(half_mask, f_act0 * a) * inv;
                float fc1 = subwarp_sum16(half_mask, f_act1 * a) * inv;
                fast_cur = (lane == 0) ? fc0 : ((lane == 1) ? fc1 : 0.0f);
            }
#elif PLASTIC && !DOPAMINE_GATED
            float a = KEY_IS_RELU ? fmaxf(h, 0.0f) : h;
            float nsq = subwarp_sum16(half_mask, a * a);
            float inv = rsqrtf(nsq + EPS_VAL);
            sKey[m][lane] = a * inv;
            __syncthreads();
            float comp_c = sqrtf(nsq + EXP_CLAMP_EPS) * inv;
            if (ablate_mode != 1) {
                float fc = 0.0f;
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    fc = fmaf(frow[j], sKey[m][j], fc);
                }
                fast_cur = fc;
            }
#endif

            bool is_dop = (tf == 2 || tf == 3);
            float ux = (tf < 2) ? ux_e : (is_dop ? ux_t : 0.0f);
            float pre_act = wh_loc + wh_cross + fast_cur + ux + my_b;
            h = (my_om_tau * h + my_tau * tanhf(pre_act)) * my_nm;
#if PLASTIC && DOPAMINE_GATED
            h_bar = (my_lam * h_bar + my_om_lam * h) * my_nm;
            if (ablate_mode != 1) {
                ep_val0 *= sGammaE[m][0];
                ep_val1 *= sGammaE[m][1];
                if (is_dop) {
                    float gh_dot = subwarp_sum16(half_mask, h * my_wgh);
                    float r_abs = fabsf(paid_obs);
                    float gate = r_abs * dev_sigmoid(gh_dot + s_bgate) * my_bmask;
                    float fke0 = subwarp_sum16(half_mask, f_act0 * ke);
                    float fke1 = subwarp_sum16(half_mask, f_act1 * ke);
                    float e0 = gate * (s_eta * paid_obs * ep_val0 - fke0);
                    float e1 = gate * (s_eta * paid_obs * ep_val1 - fke1);
                    f_act0 = fmaf(e0, ke, f_act0);
                    f_act1 = fmaf(e1, ke, f_act1);
                    ep_val0 *= (1.0f - gate);
                    ep_val1 *= (1.0f - gate);
                    if (collect_stats && k == 0 && lane == 0) {
                        gf_acc += gate;
                        if (m == 0) {
                            mf_acc += paid_obs * paid_obs;
                            r_den += r_abs;
                        }
                    }
                }
            }
#elif PLASTIC && !DOPAMINE_GATED
            h_bar = (my_lam * h_bar + my_om_lam * h) * my_nm;
            if (ablate_mode != 1) {
                float gx = (tf < 2) ? gx_e : (is_dop ? gx_t : 0.0f);
                float mx = (tf < 2) ? mx_e : (is_dop ? mx_t : 0.0f);
                float gh_dot = subwarp_sum16(half_mask, h * my_wgh);
                float mh_dot = subwarp_sum16(half_mask, h * my_wmh);
                float gate = dev_sigmoid(gh_dot + gx + s_bgate) * my_bmask;
                float mod = tanhf(mh_dot + mx + s_bmod) * my_bmask;
                float post = my_alpha * h + my_om_alpha * h_bar;
                float err = gate * (comp_c * s_eta * mod * post - fast_cur);
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    frow[j] = fmaf(err, sKey[m][j], frow[j]);
                }
                if (collect_stats && k == 0 && lane == 0) {
                    gf_acc += gate;
                    mf_acc += mod * mod;
                }
            }
#endif
        }

#if PLASTIC
        if (collect_stats && k == 0) {
            if (lane == 0) {
#if DOPAMINE_GATED
                sModStats[m] = gf_acc;
#else
                sModStats[m] = 0.5f * (gp_acc / 8.0f + gf_acc / 6.0f);
#endif
            }
            __syncthreads();
            if (i == 0) {
                float g_tot = 0.0f;
                for (int mb = 0; mb < N_BLOCKS; ++mb) g_tot += sModStats[mb];
#if DOPAMINE_GATED
                float denom = fmaxf(r_den, 1e-6f);
                l_g_sum += (g_tot / act_block_cnt) / denom;
                l_msq_sum += mf_acc / denom;
#else
                l_g_sum += g_tot / act_block_cnt;
                l_msq_sum += 0.5f * (mp_acc / 8.0f + mf_acc / 6.0f);
#endif
            }
            __syncthreads();
        }
#endif
    }

    if (k == 0 && return_core_activity) {
        atomicAdd(&out_h_abs[i], l_h_abs / (float)(L * V));
        if (out_var_h) atomicAdd(&out_var_h[i], l_var_h / (float)(L * V * 14));
        if (i < PORTS_DIM) {
            atomicAdd(&out_x_abs[i], sXAbs[i] / (float)(L * V * 14));
        }
        if (out_cov_x) {
            float inv_covx = 1.0f / (float)(L * V * 6);
            for (int idx = i; idx < PORTS_DIM * PORTS_DIM; idx += N_DIM) {
                int r = idx / PORTS_DIM;
                int c = idx % PORTS_DIM;
                atomicAdd(&out_cov_x[idx], sCovX[r][c] * inv_covx);
            }
        }
        if (out_cov_h_blocks) {
            float inv_covh = 1.0f / (float)(L * V * 14);
            for (int idx = i; idx < N_BLOCKS * 289; idx += N_DIM) {
                int mb = idx / 289;
                int rem = idx % 289;
                atomicAdd(&out_cov_h_blocks[idx], sCovH[mb][rem / 17][rem % 17] * inv_covh);
            }
        }
    }

#if PLASTIC
    if (k == 0 && collect_stats) {
        float f_sq_local = 0.0f;
        if (ablate_mode != 1) {
#if DOPAMINE_GATED
            f_sq_local = f_act0 * f_act0 + f_act1 * f_act1;
#else
            #pragma unroll
            for (int j = 0; j < 16; ++j) f_sq_local = fmaf(frow[j], frow[j], f_sq_local);
#endif
        }
        f_sq_local = subwarp_sum16(half_mask, f_sq_local) * my_bmask;
        if (lane == 0) sModStats[m] = f_sq_local;
        __syncthreads();
        if (i == 0) {
            float f_tot = 0.0f;
            for (int mb = 0; mb < N_BLOCKS; ++mb) f_tot += sModStats[mb];
            float lv_inv = 1.0f / (float)(L * V);
            atomicAdd(&out_core_stats[0], l_g_sum * lv_inv);
            atomicAdd(&out_core_stats[1], l_msq_sum * lv_inv);
            atomicAdd(&out_core_stats[2], sqrtf(fmaxf(f_tot, 0.0f)) / (float)L);
        }
    }
#endif

    if (i == 0) {
        if (k == 0) {
            atomicAdd(&out_opp_stats[0], l_opp_hits);
            atomicAdd(&out_opp_stats[1], l_opp_cnt);
        }
        atomicAdd(&out_mean_reward[k], l_paid_sum / (float)(L * V));
    }
}
"""
    return (header + kernel).encode("utf8")


def _dense_multi_era_kernel_source(
    n_dim: int,
    ports_dim: int = 24,
    key_is_relu: int = 1,
    plastic: int = 1,
    dopamine_gated: int = 1,
) -> bytes:
    """Fast single-warp register-resident dense multi-era kernel supporting arbitrary `ports_dim <= 32`."""
    if not 2 <= n_dim <= 32:
        raise ValueError(f"n_dim must satisfy 2 <= n_dim <= 32, got {n_dim}")
    if not 8 <= ports_dim <= 32:
        raise ValueError(f"ports_dim must satisfy 8 <= ports_dim <= 32, got {ports_dim}")
    p_ext = int(ports_dim) - 2
    header = f"""
#define N_DIM {int(n_dim)}
#define N_PAD {int(n_dim) + 1}
#define PORTS_DIM {int(ports_dim)}
#define P_EXT {p_ext}
#define KEY_IS_RELU {int(key_is_relu)}
#define PLASTIC {int(plastic)}
#define DOPAMINE_GATED {int(dopamine_gated)}
#define EPS_VAL 1e-4f
#define LOGIT_CAP_VAL 6.0f
#define EXP_CLAMP_EPS 1e-12f

__device__ __forceinline__ float dev_sigmoid(float x) {{
    return 1.0f / (1.0f + expf(-x));
}}

__device__ __forceinline__ float warp_sum32(float v) {{
    v += __shfl_xor_sync(0xffffffffu, v, 16, 32);
    v += __shfl_xor_sync(0xffffffffu, v, 8, 32);
    v += __shfl_xor_sync(0xffffffffu, v, 4, 32);
    v += __shfl_xor_sync(0xffffffffu, v, 2, 32);
    v += __shfl_xor_sync(0xffffffffu, v, 1, 32);
    return v;
}}
"""
    kernel = r"""
extern "C" __global__ void fused_dense_multi_era_rollout(
    const float* __restrict__ w_eff,        // (K, N, N)
    const float* __restrict__ u_eff,        // (K, N, PORTS_DIM)
    const float* __restrict__ b,            // (K, N)
    const float* __restrict__ tau,          // (K, N)
    const float* __restrict__ lam,          // (K, N)
    const float* __restrict__ alpha,        // (K, N)
    const float* __restrict__ eta,          // (K,)
    const float* __restrict__ gain,         // (K,)
    const float* __restrict__ nm,           // (K, N)
    const float* __restrict__ w_gate_h,     // (K, N)
    const float* __restrict__ w_gate_x,     // (K, PORTS_DIM)
    const float* __restrict__ b_gate,       // (K,)
    const float* __restrict__ w_mod_h,      // (K, N)
    const float* __restrict__ w_mod_x,      // (K, PORTS_DIM)
    const float* __restrict__ b_mod,        // (K,)
    const int*   __restrict__ port_perm,    // (PORTS_DIM,) or nullptr
    const float* __restrict__ cue_bank,     // (2, P_EXT)
    const float* __restrict__ action_echo,  // (2, P_EXT)
    const int*   __restrict__ cues_idx,     // (L, V)
    const int*   __restrict__ best,         // (L, V, 2)
    const int*   __restrict__ dist_dir,     // (L, V)
    const float* __restrict__ draws,        // (L, V)
    const float* __restrict__ rand_payoff,  // (L, V)
    float*       __restrict__ out_mean_reward, // (K,)
    float*       __restrict__ out_h_abs,       // (N,) or nullptr
    float*       __restrict__ out_x_abs,       // (PORTS_DIM,) or nullptr
    float*       __restrict__ out_opp_stats,   // (2,)
    float*       __restrict__ out_core_stats,  // (3,)
    float*       __restrict__ out_cov_x,       // (PORTS_DIM, PORTS_DIM) or nullptr
    float*       __restrict__ out_cov_h,       // (N+1, N+1) or nullptr
    float dist_scale, float use_shuffled, int L, int V, int return_core_activity, int collect_stats, int ablate_mode
) {
    int l = blockIdx.x;
    int k = blockIdx.y;
    if (l >= L) return;

    int i = threadIdx.x; // 0..31 (one full warp)
    __shared__ int   sPerm[PORTS_DIM];
    __shared__ float sCueRaw[2][P_EXT];
    __shared__ float sEchoRaw[2][P_EXT];
    __shared__ float sTmpX[PORTS_DIM];
    __shared__ float sXAbs[PORTS_DIM];
    __shared__ float sCovX[PORTS_DIM][PORTS_DIM];
    __shared__ float sCovH[N_PAD][N_PAD];
    __shared__ float sH[N_DIM];
    __shared__ float s_gain;
    __shared__ int   sDoor;
    __shared__ float sPaidObs;
    __shared__ int   sPaidPos;
#if PLASTIC
    __shared__ float s_eta;
    __shared__ float s_bgate;
#endif
#if PLASTIC && DOPAMINE_GATED
    __shared__ float sNmEff[2];
    __shared__ float sGammaE[2];
#endif
#if PLASTIC && !DOPAMINE_GATED
    __shared__ float sKey[N_DIM];
    __shared__ float s_bmod;
    __shared__ float sCueGx[2], sCueMx[2], sEchoGx[2], sEchoMx[2], sTasteGx[2], sTasteMx[2];
#endif

    if (i < PORTS_DIM) {
        sPerm[i] = port_perm ? port_perm[i] : i;
        sXAbs[i] = 0.0f;
        for (int q = 0; q < PORTS_DIM; ++q) sCovX[i][q] = 0.0f;
    }
    for (int idx = i; idx < 2 * P_EXT; idx += 32) {
        sCueRaw[idx / P_EXT][idx % P_EXT] = cue_bank[idx];
        sEchoRaw[idx / P_EXT][idx % P_EXT] = action_echo[idx];
    }
    if (return_core_activity && k == 0 && out_cov_h) {
        for (int idx = i; idx < N_PAD * N_PAD; idx += 32) {
            sCovH[idx / N_PAD][idx % N_PAD] = 0.0f;
        }
    }
    if (i == 0) {
        s_gain = gain[k];
#if PLASTIC
        s_eta = eta[k];
        s_bgate = b_gate[k];
#endif
#if PLASTIC && !DOPAMINE_GATED
        s_bmod = b_mod[k];
#endif
    }
    __syncwarp();

    float ux_cue0 = 0.0f, ux_cue1 = 0.0f, ux_echo0 = 0.0f, ux_echo1 = 0.0f, ux_taste0 = 0.0f, ux_taste1 = 0.0f;
    float my_nm = (i < N_DIM) ? nm[k * N_DIM + i] : 0.0f;
    if (i < N_DIM) {
        int u_base = (k * N_DIM + i) * PORTS_DIM;
        for (int q = 0; q < PORTS_DIM; ++q) {
            float uv = u_eff[u_base + q];
            int rp = sPerm[q];
            if (rp < P_EXT) {
                ux_cue0 = fmaf(uv, sCueRaw[0][rp], ux_cue0);
                ux_cue1 = fmaf(uv, sCueRaw[1][rp], ux_cue1);
                ux_echo0 = fmaf(uv, sEchoRaw[0][rp], ux_echo0);
                ux_echo1 = fmaf(uv, sEchoRaw[1][rp], ux_echo1);
            } else if (rp == P_EXT) {
                ux_taste1 = uv;
            } else {
                ux_taste0 = uv;
            }
        }
    }
#if PLASTIC && !DOPAMINE_GATED
    if (i < 2) {
        int c = i;
        float cg = 0.0f, cm = 0.0f, eg = 0.0f, em = 0.0f, tg0 = 0.0f, tg1 = 0.0f, tm0 = 0.0f, tm1 = 0.0f;
        for (int q = 0; q < PORTS_DIM; ++q) {
            float gxv = w_gate_x[k * PORTS_DIM + q];
            float mxv = w_mod_x[k * PORTS_DIM + q];
            int rp = sPerm[q];
            if (rp < P_EXT) {
                cg = fmaf(gxv, sCueRaw[c][rp], cg); cm = fmaf(mxv, sCueRaw[c][rp], cm);
                eg = fmaf(gxv, sEchoRaw[c][rp], eg); em = fmaf(mxv, sEchoRaw[c][rp], em);
            } else if (rp == P_EXT) { tg1 = gxv; tm1 = mxv; }
            else { tg0 = gxv; tm0 = mxv; }
        }
        sCueGx[c] = cg; sCueMx[c] = cm; sEchoGx[c] = eg; sEchoMx[c] = em;
        if (c == 0) { sTasteGx[0] = tg0; sTasteGx[1] = tg1; sTasteMx[0] = tm0; sTasteMx[1] = tm1; }
    }
#endif

    float wrow[N_DIM];
    #pragma unroll
    for (int j = 0; j < N_DIM; ++j) {
        wrow[j] = (i < N_DIM) ? w_eff[(k * N_DIM + i) * N_DIM + j] : 0.0f;
    }
    int ki = k * N_DIM + i;
    float my_b = (i < N_DIM) ? b[ki] : 0.0f;
    float my_tau = (i < N_DIM) ? tau[ki] : 0.0f;
    float my_om_tau = (i < N_DIM) ? (1.0f - my_tau) : 0.0f;
    float my_lam = (i < N_DIM) ? lam[ki] : 0.0f;
    float my_om_lam = (i < N_DIM) ? (1.0f - my_lam) : 0.0f;
    float my_alpha = (i < N_DIM) ? alpha[ki] : 0.0f;
#if PLASTIC
    float my_wgh = (i < N_DIM) ? w_gate_h[ki] : 0.0f;
#endif
#if PLASTIC && DOPAMINE_GATED
    if (i < 2) {
        sNmEff[i] = my_nm;
        sGammaE[i] = 0.5f + 0.49f * my_alpha;
    }
#elif PLASTIC && !DOPAMINE_GATED
    float my_om_alpha = (i < N_DIM) ? (1.0f - my_alpha) : 0.0f;
    float my_wmh = (i < N_DIM) ? w_mod_h[ki] : 0.0f;
#endif
    __syncwarp();

    float h = 0.0f;
#if PLASTIC && DOPAMINE_GATED
    float h_bar = 0.0f, ke = 0.0f, f_act0 = 0.0f, f_act1 = 0.0f, ep0 = 0.0f, ep1 = 0.0f;
#elif PLASTIC && !DOPAMINE_GATED
    float h_bar = 0.0f;
    float frow[N_DIM];
    #pragma unroll
    for (int j = 0; j < N_DIM; ++j) frow[j] = 0.0f;
#endif

    float l_paid_sum = 0.0f, l_h_abs = 0.0f, l_opp_hits = 0.0f, l_opp_cnt = 0.0f, l_g_sum = 0.0f, l_msq_sum = 0.0f;

    for (int visit = 0; visit < V; ++visit) {
        if (ablate_mode == 2) {
            h = 0.0f;
#if PLASTIC
            h_bar = 0.0f;
#endif
        }
        int lv = l * V + visit;
        int c_idx = cues_idx[lv];
        int d_dir = dist_dir[lv];
        float ux_p = ((c_idx == 0) ? ux_cue0 : ux_cue1) + dist_scale * ((d_dir == 0) ? ux_echo0 : ux_echo1);
#if PLASTIC && !DOPAMINE_GATED
        float gx_p = sCueGx[c_idx] + dist_scale * sEchoGx[d_dir];
        float mx_p = sCueMx[c_idx] + dist_scale * sEchoMx[d_dir];
        float gp_acc = 0.0f, mp_acc = 0.0f;
#endif
        if (return_core_activity && k == 0) {
            if (i < PORTS_DIM) {
                int rq = sPerm[i];
                sTmpX[i] = (rq < P_EXT) ? (sCueRaw[c_idx][rq] + dist_scale * sEchoRaw[d_dir][rq]) : 0.0f;
            }
            __syncwarp();
            if (i < PORTS_DIM) {
                float xp = sTmpX[i];
                sXAbs[i] += 2.0f * fabsf(xp);
                if (out_cov_x) {
                    for (int q = 0; q < PORTS_DIM; ++q) sCovX[i][q] += 2.0f * xp * sTmpX[q];
                }
            }
            __syncwarp();
        }

        for (int tp = 0; tp < 8; ++tp) {
            if (i < N_DIM) sH[i] = h;
            __syncwarp();
            if (return_core_activity && k == 0 && out_cov_h) {
                if (i < N_DIM) {
                    #pragma unroll
                    for (int j = 0; j < N_DIM; ++j) sCovH[i][j] += h * sH[j];
                    sCovH[i][N_DIM] += h;
                    sCovH[N_DIM][i] += h;
                }
                if (i == 0) sCovH[N_DIM][N_DIM] += 1.0f;
            }
            float wh = 0.0f;
            #pragma unroll
            for (int j = 0; j < N_DIM; ++j) wh = fmaf(wrow[j], sH[j], wh);

            float fast_cur = 0.0f;
#if PLASTIC && DOPAMINE_GATED
            if (ablate_mode != 1) {
                float a = KEY_IS_RELU ? fmaxf(h, 0.0f) : h;
                float nsq = warp_sum32(a * a);
                float inv = rsqrtf(nsq + EPS_VAL);
                float fc0 = warp_sum32(f_act0 * a) * inv;
                float fc1 = warp_sum32(f_act1 * a) * inv;
                if (i == 0) fast_cur = fc0;
                else if (i == 1) fast_cur = fc1;
            }
#elif PLASTIC && !DOPAMINE_GATED
            float a = KEY_IS_RELU ? fmaxf(h, 0.0f) : h;
            float nsq = warp_sum32(a * a);
            float inv = rsqrtf(nsq + EPS_VAL);
            if (i < N_DIM) sKey[i] = a * inv;
            __syncwarp();
            float comp_c = sqrtf(nsq + EXP_CLAMP_EPS) * inv;
            if (ablate_mode != 1) {
                #pragma unroll
                for (int j = 0; j < N_DIM; ++j) fast_cur = fmaf(frow[j], sKey[j], fast_cur);
            }
#endif
            float ux = (tp < 2) ? ux_p : 0.0f;
            h = (my_om_tau * h + my_tau * tanhf(wh + fast_cur + ux + my_b)) * my_nm;
#if PLASTIC && DOPAMINE_GATED
            h_bar = (my_lam * h_bar + my_om_lam * h) * my_nm;
#elif PLASTIC && !DOPAMINE_GATED
            h_bar = (my_lam * h_bar + my_om_lam * h) * my_nm;
            if (ablate_mode != 1) {
                float gx = (tp < 2) ? gx_p : 0.0f;
                float mx = (tp < 2) ? mx_p : 0.0f;
                float gate = dev_sigmoid(warp_sum32(h * my_wgh) + gx + s_bgate);
                float mod = tanhf(warp_sum32(h * my_wmh) + mx + s_bmod);
                float err = gate * (comp_c * s_eta * mod * (my_alpha * h + my_om_alpha * h_bar) - fast_cur);
                #pragma unroll
                for (int j = 0; j < N_DIM; ++j) frow[j] = fmaf(err, sKey[j], frow[j]);
                if (collect_stats && k == 0 && i == 0) { gp_acc += gate; mp_acc += mod * mod; }
            }
#endif
        }

        if (return_core_activity && k == 0 && i < N_DIM) l_h_abs += fabsf(h);
        float h0 = __shfl_sync(0xffffffffu, h, 0, 32);
        float h1 = __shfl_sync(0xffffffffu, h, 1, 32);
        if (i == 0) {
            float logit = LOGIT_CAP_VAL * tanhf((s_gain * (h1 - h0)) / LOGIT_CAP_VAL);
            int door = (draws[lv] < dev_sigmoid(logit)) ? 1 : 0;
            int b0 = best[lv * 2 + 0], b1 = best[lv * 2 + 1];
            float paid_true = (door == ((c_idx == 0) ? b0 : b1)) ? 1.0f : -1.0f;
            if (k == 0 && visit >= 2 && b0 != b1) {
                l_opp_cnt += 1.0f;
                if (paid_true > 0.0f) l_opp_hits += 1.0f;
            }
            float paid_obs = use_shuffled * rand_payoff[lv] + (1.0f - use_shuffled) * paid_true;
            l_paid_sum += paid_obs;
            sDoor = door; sPaidObs = paid_obs; sPaidPos = (paid_obs > 0.0f) ? 1 : 0;
        }
        __syncwarp();
        int door = sDoor;
        float paid_obs = sPaidObs;
        int paid_pos = sPaidPos;

#if PLASTIC && DOPAMINE_GATED
        if (ablate_mode != 1) {
            float ahb = KEY_IS_RELU ? fmaxf(h_bar, 0.0f) : h_bar;
            ke = ahb * rsqrtf(warp_sum32(ahb * ahb) + EPS_VAL);
            float sgn = 2.0f * (float)door - 1.0f;
            ep0 = -sgn * sNmEff[0];
            ep1 =  sgn * sNmEff[1];
        }
#endif
        if (return_core_activity && k == 0) {
            if (i < PORTS_DIM) {
                int rq = sPerm[i];
                sTmpX[i] = (rq < P_EXT) ? sEchoRaw[door][rq] : 0.0f;
            }
            __syncwarp();
            if (i < PORTS_DIM) {
                float xe = sTmpX[i];
                sXAbs[i] += 2.0f * fabsf(xe);
                if (out_cov_x) {
                    for (int q = 0; q < PORTS_DIM; ++q) sCovX[i][q] += 2.0f * xe * sTmpX[q];
                }
                if (sPerm[i] == (paid_pos ? P_EXT : (P_EXT + 1))) {
                    sXAbs[i] += 2.0f;
                    if (out_cov_x) sCovX[i][i] += 2.0f;
                }
            }
            __syncwarp();
        }

        float ux_e = (door == 0) ? ux_echo0 : ux_echo1;
        float ux_t = (paid_pos == 0) ? ux_taste0 : ux_taste1;
#if PLASTIC && !DOPAMINE_GATED
        float gx_e = sEchoGx[door], mx_e = sEchoMx[door], gx_t = sTasteGx[paid_pos], mx_t = sTasteMx[paid_pos];
#endif
#if PLASTIC
        float gf_acc = 0.0f, mf_acc = 0.0f, r_den = 0.0f;
#endif
        for (int tf = 0; tf < 6; ++tf) {
            if (i < N_DIM) sH[i] = h;
            __syncwarp();
            if (return_core_activity && k == 0 && out_cov_h) {
                if (i < N_DIM) {
                    #pragma unroll
                    for (int j = 0; j < N_DIM; ++j) sCovH[i][j] += h * sH[j];
                    sCovH[i][N_DIM] += h;
                    sCovH[N_DIM][i] += h;
                }
                if (i == 0) sCovH[N_DIM][N_DIM] += 1.0f;
            }
            float wh = 0.0f;
            #pragma unroll
            for (int j = 0; j < N_DIM; ++j) wh = fmaf(wrow[j], sH[j], wh);

            float fast_cur = 0.0f;
#if PLASTIC && DOPAMINE_GATED
            if (ablate_mode != 1) {
                float a = KEY_IS_RELU ? fmaxf(h, 0.0f) : h;
                float nsq = warp_sum32(a * a);
                float inv = rsqrtf(nsq + EPS_VAL);
                float fc0 = warp_sum32(f_act0 * a) * inv;
                float fc1 = warp_sum32(f_act1 * a) * inv;
                if (i == 0) fast_cur = fc0;
                else if (i == 1) fast_cur = fc1;
            }
#elif PLASTIC && !DOPAMINE_GATED
            float a = KEY_IS_RELU ? fmaxf(h, 0.0f) : h;
            float nsq = warp_sum32(a * a);
            float inv = rsqrtf(nsq + EPS_VAL);
            if (i < N_DIM) sKey[i] = a * inv;
            __syncwarp();
            float comp_c = sqrtf(nsq + EXP_CLAMP_EPS) * inv;
            if (ablate_mode != 1) {
                #pragma unroll
                for (int j = 0; j < N_DIM; ++j) fast_cur = fmaf(frow[j], sKey[j], fast_cur);
            }
#endif
            bool is_dop = (tf == 2 || tf == 3);
            float ux = (tf < 2) ? ux_e : (is_dop ? ux_t : 0.0f);
            h = (my_om_tau * h + my_tau * tanhf(wh + fast_cur + ux + my_b)) * my_nm;
#if PLASTIC && DOPAMINE_GATED
            h_bar = (my_lam * h_bar + my_om_lam * h) * my_nm;
            if (ablate_mode != 1) {
                ep0 *= sGammaE[0]; ep1 *= sGammaE[1];
                if (is_dop) {
                    float gh_dot = warp_sum32(h * my_wgh);
                    float r_abs = fabsf(paid_obs);
                    float gate = r_abs * dev_sigmoid(gh_dot + s_bgate);
                    float fke0 = warp_sum32(f_act0 * ke);
                    float fke1 = warp_sum32(f_act1 * ke);
                    f_act0 = fmaf(gate * (s_eta * paid_obs * ep0 - fke0), ke, f_act0);
                    f_act1 = fmaf(gate * (s_eta * paid_obs * ep1 - fke1), ke, f_act1);
                    ep0 *= (1.0f - gate); ep1 *= (1.0f - gate);
                    if (collect_stats && k == 0 && i == 0) { gf_acc += gate; mf_acc += paid_obs * paid_obs; r_den += r_abs; }
                }
            }
#elif PLASTIC && !DOPAMINE_GATED
            h_bar = (my_lam * h_bar + my_om_lam * h) * my_nm;
            if (ablate_mode != 1) {
                float gx = (tf < 2) ? gx_e : (is_dop ? gx_t : 0.0f);
                float mx = (tf < 2) ? mx_e : (is_dop ? mx_t : 0.0f);
                float gate = dev_sigmoid(warp_sum32(h * my_wgh) + gx + s_bgate);
                float mod = tanhf(warp_sum32(h * my_wmh) + mx + s_bmod);
                float err = gate * (comp_c * s_eta * mod * (my_alpha * h + my_om_alpha * h_bar) - fast_cur);
                #pragma unroll
                for (int j = 0; j < N_DIM; ++j) frow[j] = fmaf(err, sKey[j], frow[j]);
                if (collect_stats && k == 0 && i == 0) { gf_acc += gate; mf_acc += mod * mod; }
            }
#endif
        }
#if PLASTIC
        if (collect_stats && k == 0 && i == 0) {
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

    if (k == 0 && return_core_activity) {
        if (i < N_DIM) atomicAdd(&out_h_abs[i], l_h_abs / (float)(L * V));
        if (i < PORTS_DIM) atomicAdd(&out_x_abs[i], sXAbs[i] / (float)(L * V * 14));
        if (out_cov_x) {
            float inv_cx = 1.0f / (float)(L * V * 6);
            for (int idx = i; idx < PORTS_DIM * PORTS_DIM; idx += 32) {
                atomicAdd(&out_cov_x[idx], sCovX[idx / PORTS_DIM][idx % PORTS_DIM] * inv_cx);
            }
        }
        if (out_cov_h) {
            float inv_ch = 1.0f / (float)(L * V * 14);
            for (int idx = i; idx < N_PAD * N_PAD; idx += 32) {
                atomicAdd(&out_cov_h[idx], sCovH[idx / N_PAD][idx % N_PAD] * inv_ch);
            }
        }
    }
#if PLASTIC
    if (k == 0 && collect_stats) {
        float f_sq = 0.0f;
        if (ablate_mode != 1) {
#if DOPAMINE_GATED
            f_sq = f_act0 * f_act0 + f_act1 * f_act1;
#else
            #pragma unroll
            for (int j = 0; j < N_DIM; ++j) f_sq = fmaf(frow[j], frow[j], f_sq);
#endif
        }
        f_sq = warp_sum32(f_sq);
        if (i == 0) {
            float lv_inv = 1.0f / (float)(L * V);
            atomicAdd(&out_core_stats[0], l_g_sum * lv_inv);
            atomicAdd(&out_core_stats[1], l_msq_sum * lv_inv);
            atomicAdd(&out_core_stats[2], sqrtf(fmaxf(f_sq, 0.0f)) / (float)L);
        }
    }
#endif
    if (i == 0) {
        if (k == 0) {
            atomicAdd(&out_opp_stats[0], l_opp_hits);
            atomicAdd(&out_opp_stats[1], l_opp_cnt);
        }
        atomicAdd(&out_mean_reward[k], l_paid_sum / (float)(L * V));
    }
}
"""
    return (header + kernel).encode("utf8")


def cuda_modular_available(
    device: torch.device | str | None = None,
    n_blocks: int = 8,
    ports_dim: int = 24,
    d_cross: int = 8,
) -> bool:
    if not torch.cuda.is_available() or n_blocks not in (2, 4, 8):
        return False
    dev = torch.device("cuda" if device is None else device)
    if dev.type != "cuda":
        return False
    try:
        _get_nvrtc_backend().get_modular_function(dev, int(n_blocks), int(ports_dim), int(d_cross), 1, 1, 1)
        return True
    except Exception:
        return False


def cuda_dense_multi_era_available(
    device: torch.device | str | None = None,
    n_dim: int = 24,
    ports_dim: int = 24,
) -> bool:
    if not torch.cuda.is_available() or not (2 <= int(n_dim) <= 32):
        return False
    dev = torch.device("cuda" if device is None else device)
    if dev.type != "cuda":
        return False
    try:
        _get_nvrtc_backend().get_dense_multi_era_function(dev, int(n_dim), int(ports_dim), 1, 1, 1)
        return True
    except Exception:
        return False


class FusedModularMultiEraRunner:
    """Register-resident NVRTC runner for block-modular `N=32/64/128` 10-era graphs."""

    def __init__(
        self,
        n_blocks: int,
        k_pop: int,
        *,
        ports_dim: int = 24,
        d_cross: int = 8,
        key_mode: str = "relu",
        plastic: bool = True,
        dopamine_gated: bool = True,
        device: torch.device,
    ) -> None:
        self.n_blocks = int(n_blocks)
        self.width = self.n_blocks * 16
        self.ports_dim = int(ports_dim)
        self.d_cross = int(d_cross)
        self.k_pop = int(k_pop)
        self.key_is_relu = 1 if key_mode == "relu" else 0
        self.plastic = 1 if plastic else 0
        self.dopamine_gated = 1 if dopamine_gated else 0
        self.device = torch.device(device)
        self.backend = _get_nvrtc_backend()
        _, self.fn_mod = self.backend.get_modular_function(
            self.device,
            self.n_blocks,
            self.ports_dim,
            self.d_cross,
            self.key_is_relu,
            self.plastic,
            self.dopamine_gated,
        )
        dev = self.device
        self.out_mean_reward = torch.zeros((self.k_pop,), device=dev, dtype=torch.float32)
        self.out_h_abs = torch.zeros((self.width,), device=dev, dtype=torch.float32)
        self.out_x_abs = torch.zeros((self.ports_dim,), device=dev, dtype=torch.float32)
        self.out_opp_stats = torch.zeros((2,), device=dev, dtype=torch.float32)
        self.out_core_stats = torch.zeros((3,), device=dev, dtype=torch.float32)
        self.out_cov_x = torch.zeros((self.ports_dim, self.ports_dim), device=dev, dtype=torch.float32)
        self.out_cov_h_blocks = torch.zeros((self.n_blocks, 17, 17), device=dev, dtype=torch.float32)
        self.out_var_h = torch.zeros((self.width,), device=dev, dtype=torch.float32)
        self.last_cov_x: torch.Tensor | None = None
        self.last_cov_h_blocks: torch.Tensor | None = None
        self.last_var_h: torch.Tensor | None = None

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
        return_cov: bool = False,
        ablate: str | None = None,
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
        (
            w_loc, w_cross, idx_cross, u_eff, b, tau, lam, alpha, eta, gain,
            nm, block_mask, w_gh, w_gx, b_gate, w_mh, w_mx, b_mod,
        ) = cached
        params = (
            w_loc.contiguous(),
            w_cross.contiguous(),
            idx_cross.to(dtype=torch.int32).contiguous(),
            u_eff.contiguous(),
            b.contiguous(),
            tau.contiguous(),
            lam.contiguous(),
            alpha.contiguous(),
            eta.reshape(-1).contiguous(),
            gain.reshape(-1).contiguous(),
            nm.contiguous(),
            block_mask.contiguous(),
            w_gh.contiguous(),
            w_gx.contiguous(),
            b_gate.reshape(-1).contiguous(),
            w_mh.contiguous(),
            w_mx.contiguous(),
            b_mod.reshape(-1).contiguous(),
        )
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
            self.out_var_h.zero_()
        if collect_stats:
            self.out_core_stats.zero_()
        use_cov = bool(return_cov and return_core_activity)
        if use_cov:
            self.out_cov_x.zero_()
            self.out_cov_h_blocks.zero_()
        ablate_code = 0 if ablate is None else (1 if ablate == "zero_F" else 2)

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
            ctypes.c_uint64(self.out_cov_h_blocks.data_ptr() if use_cov else 0),
            ctypes.c_uint64(self.out_var_h.data_ptr() if return_core_activity else 0),
            ctypes.c_float(float(distractor_scale)),
            ctypes.c_float(1.0 if use_shuffled else 0.0),
            ctypes.c_int(lives),
            ctypes.c_int(visits),
            ctypes.c_int(1 if return_core_activity else 0),
            ctypes.c_int(1 if collect_stats else 0),
            ctypes.c_int(ablate_code),
        ]
        _launch(self.backend, self.fn_mod, (lives, cur_k, 1), (self.width, 1, 1), c_args, dev)

        self.last_cov_x = self.out_cov_x if use_cov else None
        self.last_cov_h_blocks = self.out_cov_h_blocks if use_cov else None
        self.last_var_h = self.out_var_h if return_core_activity else None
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


class FusedDenseMultiEraRunner:
    """Register-resident NVRTC runner for dense `N <= 32` graphs on general `ports_dim <= 32`."""

    def __init__(
        self,
        width: int,
        k_pop: int,
        *,
        ports_dim: int = 24,
        key_mode: str = "relu",
        plastic: bool = True,
        dopamine_gated: bool = True,
        device: torch.device,
    ) -> None:
        self.width = int(width)
        self.ports_dim = int(ports_dim)
        self.k_pop = int(k_pop)
        self.key_is_relu = 1 if key_mode == "relu" else 0
        self.plastic = 1 if plastic else 0
        self.dopamine_gated = 1 if dopamine_gated else 0
        self.device = torch.device(device)
        self.backend = _get_nvrtc_backend()
        _, self.fn_dm = self.backend.get_dense_multi_era_function(
            self.device, self.width, self.ports_dim, self.key_is_relu, self.plastic, self.dopamine_gated
        )
        dev = self.device
        self.out_mean_reward = torch.zeros((self.k_pop,), device=dev, dtype=torch.float32)
        self.out_h_abs = torch.zeros((self.width,), device=dev, dtype=torch.float32)
        self.out_x_abs = torch.zeros((self.ports_dim,), device=dev, dtype=torch.float32)
        self.out_opp_stats = torch.zeros((2,), device=dev, dtype=torch.float32)
        self.out_core_stats = torch.zeros((3,), device=dev, dtype=torch.float32)
        self.out_cov_x = torch.zeros((self.ports_dim, self.ports_dim), device=dev, dtype=torch.float32)
        self.out_cov_h = torch.zeros((self.width + 1, self.width + 1), device=dev, dtype=torch.float32)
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
        return_cov: bool = False,
        ablate: str | None = None,
    ):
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
        use_cov = bool(return_cov and return_core_activity)
        if use_cov:
            self.out_cov_x.zero_()
            self.out_cov_h.zero_()
        ablate_code = 0 if ablate is None else (1 if ablate == "zero_F" else 2)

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
            ctypes.c_int(ablate_code),
        ]
        _launch(self.backend, self.fn_dm, (lives, cur_k, 1), (32, 1, 1), c_args, dev)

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

