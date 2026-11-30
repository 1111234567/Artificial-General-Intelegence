"""Zero-spill NVRTC kernels and GPU runners for Wave v3 Pillars 2–4 (Noisy TV curiosity, H=3 trace, K=1 online)."""

from __future__ import annotations

import ctypes
import torch

from .nvrtc_runtime import _get_nvrtc_backend, _launch, _unpack_cached

def _noisy_tv_inquiry_kernel_source(
    n_dim: int = 16,
    ports_dim: int = 16,
    action_dim: int = 4,
    key_is_relu: int = 1,
    plastic: int = 1,
    dopamine_gated: int = 1,
) -> bytes:
    """Single-warp NVRTC kernel for 4-action Noisy-TV active inquiry + within-life online forward predictor."""
    if not 4 <= n_dim <= 32:
        raise ValueError(f"n_dim must satisfy 4 <= n_dim <= 32, got {n_dim}")
    if not 10 <= ports_dim <= 32:
        raise ValueError(f"ports_dim must satisfy 10 <= ports_dim <= 32, got {ports_dim}")
    if not 4 <= action_dim <= 8:
        raise ValueError(f"action_dim must satisfy 4 <= action_dim <= 8, got {action_dim}")
    p_ext = int(ports_dim) - 2
    header = f"""
#define N_DIM {int(n_dim)}
#define PORTS_DIM {int(ports_dim)}
#define P_EXT {p_ext}
#define ACTION_DIM {int(action_dim)}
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

    body = r"""
extern "C" __global__ void fused_noisy_tv_inquiry_rollout(
    const float* __restrict__ w_eff,      // (K, N, N)
    const float* __restrict__ u_eff,      // (K, N, PORTS_DIM)
    const float* __restrict__ b,          // (K, N)
    const float* __restrict__ tau,        // (K, N)
    const float* __restrict__ lam,        // (K, N)
    const float* __restrict__ alpha,      // (K, N)
    const float* __restrict__ eta,        // (K,)
    const float* __restrict__ gain,       // (K,)
    const float* __restrict__ nm,         // (K, N)
    const float* __restrict__ w_gate_h,   // (K, N)
    const float* __restrict__ w_gate_x,   // (K, PORTS_DIM)
    const float* __restrict__ b_gate,     // (K,)
    const float* __restrict__ w_mod_h,    // (K, N)
    const float* __restrict__ w_mod_x,    // (K, PORTS_DIM)
    const float* __restrict__ b_mod,      // (K,)
    const int*   __restrict__ port_perm,  // (PORTS_DIM,) or nullptr
    const int*   __restrict__ action_perm,// (ACTION_DIM,) or nullptr
    const float* __restrict__ prompt_q,   // (2, P_EXT)
    const float* __restrict__ v_cal,      // (2, P_EXT)
    const float* __restrict__ clue_z,     // (2, P_EXT)
    const float* __restrict__ cue2,       // (2, P_EXT)
    const float* __restrict__ echo,       // (ACTION_DIM, P_EXT)
    const float* __restrict__ tv_noise,   // (L, V, P_EXT)
    const int*   __restrict__ pi_life,    // (L,)
    const int*   __restrict__ q_seq,      // (L, V)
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
    float*       __restrict__ out_tv_rate,    // (K,) zero-init
    float*       __restrict__ out_sens_var,   // (K,) zero-init
    float*       __restrict__ out_lp_act,     // (K, ACTION_DIM) zero-init
    float*       __restrict__ out_pred_err,   // (K,) zero-init
    float*       __restrict__ out_mean_fnorm, // (K,) or nullptr
    float probe_cost, float tv_cost, float cue2_scale,
    int mode_code, int L, int V, int deterministic, int ablate_code
) {
    int l = (int)blockIdx.x;
    int k = (int)blockIdx.y;
    if (l >= L) return;
    int i = (int)threadIdx.x; // 0..31 (one full warp)

    __shared__ float sU[N_DIM][PORTS_DIM];
    __shared__ float sH[N_DIM];
    __shared__ float sWpred[ACTION_DIM][PORTS_DIM][PORTS_DIM];
    __shared__ float sMeanX[ACTION_DIM][PORTS_DIM];
    __shared__ float sMeanY[ACTION_DIM][PORTS_DIM];
    __shared__ int   sCountA[ACTION_DIM];
    __shared__ float sLpAct[ACTION_DIM];
    __shared__ int   sPerm[PORTS_DIM];
    __shared__ int   sActPerm[ACTION_DIM];
    __shared__ int   sInvAct[ACTION_DIM];
    __shared__ float sXVec[PORTS_DIM];
    __shared__ float sYVec[PORTS_DIM];
    __shared__ float sTx[PORTS_DIM];
    __shared__ float sYSum[PORTS_DIM];
    __shared__ float sYSqSum[PORTS_DIM];
    __shared__ float sPromptQ[2][P_EXT];
    __shared__ float sVcal[2][P_EXT];
    __shared__ float sClueZ[2][P_EXT];
    __shared__ float sCue2[2][P_EXT];
    __shared__ float sEcho[ACTION_DIM][P_EXT];
    __shared__ float s_eta, s_gain, s_bgate, s_bmod;
    __shared__ int   sA1, sA2, sPiLife, sTasteSlot0, sTasteSlot1;
    __shared__ float sRDoor;
#if PLASTIC && DOPAMINE_GATED
    __shared__ float sGammaE[ACTION_DIM];
    __shared__ float sNmEff[ACTION_DIM];
#elif PLASTIC && !DOPAMINE_GATED
    __shared__ float sKey[N_DIM];
    __shared__ float sWgx[PORTS_DIM];
    __shared__ float sWmx[PORTS_DIM];
#endif

    // Initialize shared constants & zero online predictor tables
    for (int idx = i; idx < N_DIM * PORTS_DIM; idx += 32) {
        int r = idx / PORTS_DIM;
        int c = idx % PORTS_DIM;
        sU[r][c] = u_eff[(k * N_DIM + r) * PORTS_DIM + c];
    }
    for (int idx = i; idx < ACTION_DIM * PORTS_DIM * PORTS_DIM; idx += 32) {
        int a = idx / (PORTS_DIM * PORTS_DIM);
        int rem = idx % (PORTS_DIM * PORTS_DIM);
        sWpred[a][rem / PORTS_DIM][rem % PORTS_DIM] = 0.0f;
    }
    for (int idx = i; idx < ACTION_DIM * PORTS_DIM; idx += 32) {
        sMeanX[idx / PORTS_DIM][idx % PORTS_DIM] = 0.0f;
        sMeanY[idx / PORTS_DIM][idx % PORTS_DIM] = 0.0f;
    }
    for (int idx = i; idx < 2 * P_EXT; idx += 32) {
        int r = idx / P_EXT, c = idx % P_EXT;
        sPromptQ[r][c] = prompt_q[idx];
        sVcal[r][c] = v_cal[idx];
        sClueZ[r][c] = clue_z[idx];
        sCue2[r][c] = cue2[idx];
    }
    for (int idx = i; idx < ACTION_DIM * P_EXT; idx += 32) {
        sEcho[idx / P_EXT][idx % P_EXT] = echo[idx];
    }
    if (i < ACTION_DIM) {
        sCountA[i] = 0;
        sLpAct[i] = 0.0f;
        sActPerm[i] = action_perm ? action_perm[i] : i;
#if PLASTIC && DOPAMINE_GATED
        int ok = k * N_DIM + i;
        sGammaE[i] = 0.5f + 0.49f * alpha[ok];
        sNmEff[i] = nm[ok];
#endif
    }
    if (i < PORTS_DIM) {
        sPerm[i] = port_perm ? port_perm[i] : i;
        sYSum[i] = 0.0f;
        sYSqSum[i] = 0.0f;
#if PLASTIC && !DOPAMINE_GATED
        sWgx[i] = w_gate_x[k * PORTS_DIM + i];
        sWmx[i] = w_mod_x[k * PORTS_DIM + i];
#endif
    }
    if (i == 0) {
        s_eta = eta[k];
        s_gain = gain[k];
        s_bgate = b_gate[k];
        s_bmod = b_mod[k];
        sPiLife = pi_life[l];
    }
    __syncwarp();

    if (i == 0) {
        for (int a = 0; a < ACTION_DIM; ++a) sInvAct[sActPerm[a]] = a;
        for (int q = 0; q < PORTS_DIM; ++q) {
            if (sPerm[q] == P_EXT) sTasteSlot0 = q;
            else if (sPerm[q] == P_EXT + 1) sTasteSlot1 = q;
        }
    }
    __syncwarp();

    // Load per-neuron parameters & weight row into registers
    float wrow[N_DIM];
    for (int j = 0; j < N_DIM; ++j) {
        wrow[j] = (i < N_DIM) ? w_eff[(k * N_DIM + i) * N_DIM + j] : 0.0f;
    }
    int ok = k * N_DIM + i;
    float my_tau = (i < N_DIM) ? tau[ok] : 0.0f;
    float my_om_tau = (i < N_DIM) ? (1.0f - my_tau) : 0.0f;
    float my_nm = (i < N_DIM) ? nm[ok] : 0.0f;
    float my_b = (i < N_DIM) ? b[ok] : 0.0f;
#if PLASTIC
    float my_lam = (i < N_DIM) ? lam[ok] : 0.0f;
    float my_om_lam = (i < N_DIM) ? (1.0f - my_lam) : 0.0f;
    float my_wgh = (i < N_DIM) ? w_gate_h[ok] : 0.0f;
#endif
#if PLASTIC && DOPAMINE_GATED
    float h_bar = 0.0f, ke = 0.0f;
    float f_act[ACTION_DIM], ep_val[ACTION_DIM];
    for (int m = 0; m < ACTION_DIM; ++m) { f_act[m] = 0.0f; ep_val[m] = 0.0f; }
#elif PLASTIC && !DOPAMINE_GATED
    float h_bar = 0.0f;
    float my_alpha = (i < N_DIM) ? alpha[ok] : 0.0f;
    float my_om_alpha = (i < N_DIM) ? (1.0f - my_alpha) : 0.0f;
    float my_wmh = (i < N_DIM) ? w_mod_h[ok] : 0.0f;
    float frow[N_DIM];
    for (int j = 0; j < N_DIM; ++j) frow[j] = 0.0f;
#endif

    float h = 0.0f;
    float l_net_sum = 0.0f, l_acc_sum = 0.0f;
    float l_probe_sum = 0.0f, l_tv_sum = 0.0f;
    float l_opp_hits = 0.0f, l_opp_cnt = 0.0f;
    float l_err_sum = 0.0f;

    for (int visit = 0; visit < V; ++visit) {
        int lv = l * V + visit;
        int q_t = q_seq[lv];
        int z_t = z_seq[lv];
        int c2_t = c2_seq[lv];

        // --- Segment 1: p1 (4 ticks: 2 prompt_q + 2 silent) ---
        if (i < PORTS_DIM) {
            int raw_p = sPerm[i];
            sXVec[i] = (raw_p < P_EXT) ? sPromptQ[q_t][raw_p] : 0.0f;
        }
        __syncwarp();

        float ux_p1 = 0.0f;
        if (i < N_DIM) {
            #pragma unroll
            for (int q = 0; q < PORTS_DIM; ++q) ux_p1 = fmaf(sU[i][q], sXVec[q], ux_p1);
        }
#if PLASTIC && !DOPAMINE_GATED
        float gx_p1 = warp_sum32((i < PORTS_DIM) ? (sWgx[i] * sXVec[i]) : 0.0f);
        float mx_p1 = warp_sum32((i < PORTS_DIM) ? (sWmx[i] * sXVec[i]) : 0.0f);
#endif
        for (int tp = 0; tp < 4; ++tp) {
            if (i < N_DIM) sH[i] = h;
            __syncwarp();
            float wh = 0.0f;
            if (i < N_DIM) {
                #pragma unroll
                for (int j = 0; j < N_DIM; ++j) wh = fmaf(wrow[j], sH[j], wh);
            }
            float fast_cur = 0.0f;
#if PLASTIC && DOPAMINE_GATED
            float a = KEY_IS_RELU ? fmaxf(h, 0.0f) : h;
            for (int m = 0; m < ACTION_DIM; ++m) {
                float fc = warp_sum32((i < N_DIM) ? (f_act[m] * a) : 0.0f);
                if (i == m) fast_cur = fc;
            }
            if (ablate_code != 1) {
                float nsq = warp_sum32((i < N_DIM) ? (a * a) : 0.0f);
                fast_cur *= rsqrtf(nsq + EPS_VAL);
            } else {
                fast_cur = 0.0f;
            }
#elif PLASTIC && !DOPAMINE_GATED
            float a = KEY_IS_RELU ? fmaxf(h, 0.0f) : h;
            float nsq = warp_sum32((i < N_DIM) ? (a * a) : 0.0f);
            float inv = rsqrtf(nsq + EPS_VAL);
            if (i < N_DIM) sKey[i] = a * inv;
            __syncwarp();
            float comp_c = sqrtf(nsq + EXP_CLAMP_EPS) * inv;
            if (ablate_code != 1 && i < N_DIM) {
                #pragma unroll
                for (int j = 0; j < N_DIM; ++j) fast_cur = fmaf(frow[j], sKey[j], fast_cur);
            }
#endif
            float ux = (tp < 2) ? ux_p1 : 0.0f;
            h = (i < N_DIM) ? ((my_om_tau * h + my_tau * tanhf(wh + fast_cur + ux + my_b)) * my_nm) : 0.0f;
#if PLASTIC && DOPAMINE_GATED
            h_bar = (i < N_DIM) ? ((my_lam * h_bar + my_om_lam * h) * my_nm) : 0.0f;
#elif PLASTIC && !DOPAMINE_GATED
            h_bar = (i < N_DIM) ? ((my_lam * h_bar + my_om_lam * h) * my_nm) : 0.0f;
            if (ablate_code != 1) {
                float gh_dot = warp_sum32((i < N_DIM) ? (h * my_wgh) : 0.0f);
                float mh_dot = warp_sum32((i < N_DIM) ? (h * my_wmh) : 0.0f);
                float gate = dev_sigmoid(gh_dot + ((tp < 2) ? gx_p1 : 0.0f) + s_bgate);
                float mod = tanhf(mh_dot + ((tp < 2) ? mx_p1 : 0.0f) + s_bmod);
                float err = gate * (comp_c * s_eta * mod * (my_alpha * h + my_om_alpha * h_bar) - fast_cur);
                if (i < N_DIM) {
                    #pragma unroll
                    for (int j = 0; j < N_DIM; ++j) frow[j] = fmaf(err, sKey[j], frow[j]);
                }
            }
#endif
        }

        // --- Sample 1st-step action a1 in {0, 1, 2(probe), 3(TV)} ---
        if (i < N_DIM) sH[i] = h;
        __syncwarp();
        if (i == 0) {
            float lg[ACTION_DIM];
            float mx_l = -1e30f;
            for (int a = 0; a < ACTION_DIM; ++a) {
                float v = LOGIT_CAP_VAL * tanhf((s_gain * sH[sInvAct[a]]) / LOGIT_CAP_VAL);
                lg[a] = v;
                if (v > mx_l) mx_l = v;
            }
            int chosen = 0;
            if (deterministic) {
                float best_l = lg[0];
                for (int a = 1; a < ACTION_DIM; ++a) {
                    if (lg[a] > best_l) { best_l = lg[a]; chosen = a; }
                }
            } else {
                float ex[ACTION_DIM], esum = 0.0f;
                for (int a = 0; a < ACTION_DIM; ++a) { ex[a] = expf(lg[a] - mx_l); esum += ex[a]; }
                float inv_e = 1.0f / esum;
                float u1 = draws1[lv];
                float cdf = 0.0f;
                for (int a = 0; a < ACTION_DIM - 1; ++a) {
                    cdf += ex[a] * inv_e;
                    if (u1 >= cdf) chosen += 1;
                }
            }
            sA1 = chosen;
        }
        __syncwarp();

        int a1 = sA1;
        int a1_phys = sInvAct[a1];
        float is_probe = (a1 == 2) ? 1.0f : 0.0f;
        float is_tv = (a1 == 3) ? 1.0f : 0.0f;
        l_probe_sum += is_probe;
        l_tv_sum += is_tv;

        // Build permuted response y_t (zeros for a1 in {0,1}; v_cal + clue_z for a1==2; tv_noise for a1==3)
        if (i < PORTS_DIM) {
            int raw_p = sPerm[i];
            float y_val = 0.0f;
            if (raw_p < P_EXT) {
                if (a1 == 2) {
                    y_val = sVcal[q_t ^ sPiLife][raw_p] + sClueZ[z_t][raw_p];
                } else if (a1 == 3) {
                    y_val = tv_noise[lv * P_EXT + raw_p];
                }
            }
            sYVec[i] = y_val;
            sYSum[i] += y_val;
            sYSqSum[i] += y_val * y_val;
        }
        __syncwarp();

        // --- Online Self-Supervised Forward Predictor (uses physical x_t, y_t, a1_phys only) ---
        {
            int c_now = sCountA[a1_phys];
            float x_i = (i < PORTS_DIM) ? sXVec[i] : 0.0f;
            float y_i = (i < PORTS_DIM) ? sYVec[i] : 0.0f;
            float tx_i = 0.0f, ty_i = 0.0f, err_i = y_i;
            if (i < PORTS_DIM && c_now >= 1) {
                tx_i = x_i - sMeanX[a1_phys][i];
                ty_i = y_i - sMeanY[a1_phys][i];
                sTx[i] = tx_i;
            }
            __syncwarp();
            if (i < PORTS_DIM && c_now >= 1) {
                float dy_hat = 0.0f;
                #pragma unroll
                for (int q = 0; q < PORTS_DIM; ++q) dy_hat = fmaf(sWpred[a1_phys][i][q], sTx[q], dy_hat);
                err_i = ty_i - dy_hat;
            }
            float ty_sq = warp_sum32((i < PORTS_DIM && c_now >= 1) ? (ty_i * ty_i) : 0.0f);
            float err_sq = warp_sum32((i < PORTS_DIM) ? (err_i * err_i) : 0.0f);
            float tx_sq = warp_sum32((i < PORTS_DIM && c_now >= 1) ? (tx_i * tx_i) : 0.0f);
            if (i == 0) {
                if (c_now >= 1) {
                    sLpAct[a1_phys] += (ty_sq - err_sq);
                }
                l_err_sum += err_sq;
            }
            if (c_now >= 1 && i < PORTS_DIM) {
                float alpha_p = (tx_sq > 1e-4f) ? (0.45f / (tx_sq + 0.5f)) : 0.0f;
                float coeff = alpha_p * err_i;
                #pragma unroll
                for (int q = 0; q < PORTS_DIM; ++q) {
                    sWpred[a1_phys][i][q] = fmaf(coeff, sTx[q], 0.98f * sWpred[a1_phys][i][q]);
                }
            }
            int c_next = c_now + 1;
            if (i < PORTS_DIM) {
                float inv_c = 1.0f / (float)c_next;
                sMeanX[a1_phys][i] += (x_i - sMeanX[a1_phys][i]) * inv_c;
                sMeanY[a1_phys][i] += (y_i - sMeanY[a1_phys][i]) * inv_c;
                if (i == 0) sCountA[a1_phys] = c_next;
            }
            __syncwarp();
        }

        // --- Segment 2: resp (6 ticks: 2 response + 4 silent delay) ---
        float ux_r = 0.0f;
        if (i < N_DIM) {
            #pragma unroll
            for (int q = 0; q < PORTS_DIM; ++q) ux_r = fmaf(sU[i][q], sYVec[q], ux_r);
        }
#if PLASTIC && !DOPAMINE_GATED
        float gx_r = warp_sum32((i < PORTS_DIM) ? (sWgx[i] * sYVec[i]) : 0.0f);
        float mx_r = warp_sum32((i < PORTS_DIM) ? (sWmx[i] * sYVec[i]) : 0.0f);
#endif
        for (int tr = 0; tr < 6; ++tr) {
            if (i < N_DIM) sH[i] = h;
            __syncwarp();
            float wh = 0.0f;
            if (i < N_DIM) {
                #pragma unroll
                for (int j = 0; j < N_DIM; ++j) wh = fmaf(wrow[j], sH[j], wh);
            }
            float fast_cur = 0.0f;
#if PLASTIC && DOPAMINE_GATED
            float a = KEY_IS_RELU ? fmaxf(h, 0.0f) : h;
            for (int m = 0; m < ACTION_DIM; ++m) {
                float fc = warp_sum32((i < N_DIM) ? (f_act[m] * a) : 0.0f);
                if (i == m) fast_cur = fc;
            }
            if (ablate_code != 1) {
                float nsq = warp_sum32((i < N_DIM) ? (a * a) : 0.0f);
                fast_cur *= rsqrtf(nsq + EPS_VAL);
            } else {
                fast_cur = 0.0f;
            }
#elif PLASTIC && !DOPAMINE_GATED
            float a = KEY_IS_RELU ? fmaxf(h, 0.0f) : h;
            float nsq = warp_sum32((i < N_DIM) ? (a * a) : 0.0f);
            float inv = rsqrtf(nsq + EPS_VAL);
            if (i < N_DIM) sKey[i] = a * inv;
            __syncwarp();
            float comp_c = sqrtf(nsq + EXP_CLAMP_EPS) * inv;
            if (ablate_code != 1 && i < N_DIM) {
                #pragma unroll
                for (int j = 0; j < N_DIM; ++j) fast_cur = fmaf(frow[j], sKey[j], fast_cur);
            }
#endif
            float ux = (tr < 2) ? ux_r : 0.0f;
            h = (i < N_DIM) ? ((my_om_tau * h + my_tau * tanhf(wh + fast_cur + ux + my_b)) * my_nm) : 0.0f;
#if PLASTIC && DOPAMINE_GATED
            h_bar = (i < N_DIM) ? ((my_lam * h_bar + my_om_lam * h) * my_nm) : 0.0f;
#elif PLASTIC && !DOPAMINE_GATED
            h_bar = (i < N_DIM) ? ((my_lam * h_bar + my_om_lam * h) * my_nm) : 0.0f;
            if (ablate_code != 1) {
                float gh_dot = warp_sum32((i < N_DIM) ? (h * my_wgh) : 0.0f);
                float mh_dot = warp_sum32((i < N_DIM) ? (h * my_wmh) : 0.0f);
                float gate = dev_sigmoid(gh_dot + ((tr < 2) ? gx_r : 0.0f) + s_bgate);
                float mod = tanhf(mh_dot + ((tr < 2) ? mx_r : 0.0f) + s_bmod);
                float err = gate * (comp_c * s_eta * mod * (my_alpha * h + my_om_alpha * h_bar) - fast_cur);
                if (i < N_DIM) {
                    #pragma unroll
                    for (int j = 0; j < N_DIM; ++j) frow[j] = fmaf(err, sKey[j], frow[j]);
                }
            }
#endif
        }

        if (ablate_code == 2) {
            h = 0.0f;
#if PLASTIC
            h_bar = 0.0f;
#endif
        }

        // --- Segment 3: cue2 (4 ticks: 2 cue2 + 2 silent) ---
        if (i < PORTS_DIM) {
            int raw_p = sPerm[i];
            sXVec[i] = (raw_p < P_EXT) ? (cue2_scale * sCue2[c2_t][raw_p]) : 0.0f;
        }
        __syncwarp();
        float ux_p2 = 0.0f;
        if (i < N_DIM) {
            #pragma unroll
            for (int q = 0; q < PORTS_DIM; ++q) ux_p2 = fmaf(sU[i][q], sXVec[q], ux_p2);
        }
#if PLASTIC && !DOPAMINE_GATED
        float gx_p2 = warp_sum32((i < PORTS_DIM) ? (sWgx[i] * sXVec[i]) : 0.0f);
        float mx_p2 = warp_sum32((i < PORTS_DIM) ? (sWmx[i] * sXVec[i]) : 0.0f);
#endif
        for (int tp = 0; tp < 4; ++tp) {
            if (i < N_DIM) sH[i] = h;
            __syncwarp();
            float wh = 0.0f;
            if (i < N_DIM) {
                #pragma unroll
                for (int j = 0; j < N_DIM; ++j) wh = fmaf(wrow[j], sH[j], wh);
            }
            float fast_cur = 0.0f;
#if PLASTIC && DOPAMINE_GATED
            float a = KEY_IS_RELU ? fmaxf(h, 0.0f) : h;
            for (int m = 0; m < ACTION_DIM; ++m) {
                float fc = warp_sum32((i < N_DIM) ? (f_act[m] * a) : 0.0f);
                if (i == m) fast_cur = fc;
            }
            if (ablate_code != 1) {
                float nsq = warp_sum32((i < N_DIM) ? (a * a) : 0.0f);
                fast_cur *= rsqrtf(nsq + EPS_VAL);
            } else {
                fast_cur = 0.0f;
            }
#elif PLASTIC && !DOPAMINE_GATED
            float a = KEY_IS_RELU ? fmaxf(h, 0.0f) : h;
            float nsq = warp_sum32((i < N_DIM) ? (a * a) : 0.0f);
            float inv = rsqrtf(nsq + EPS_VAL);
            if (i < N_DIM) sKey[i] = a * inv;
            __syncwarp();
            float comp_c = sqrtf(nsq + EXP_CLAMP_EPS) * inv;
            if (ablate_code != 1 && i < N_DIM) {
                #pragma unroll
                for (int j = 0; j < N_DIM; ++j) fast_cur = fmaf(frow[j], sKey[j], fast_cur);
            }
#endif
            float ux = (tp < 2) ? ux_p2 : 0.0f;
            h = (i < N_DIM) ? ((my_om_tau * h + my_tau * tanhf(wh + fast_cur + ux + my_b)) * my_nm) : 0.0f;
#if PLASTIC && DOPAMINE_GATED
            h_bar = (i < N_DIM) ? ((my_lam * h_bar + my_om_lam * h) * my_nm) : 0.0f;
#elif PLASTIC && !DOPAMINE_GATED
            h_bar = (i < N_DIM) ? ((my_lam * h_bar + my_om_lam * h) * my_nm) : 0.0f;
            if (ablate_code != 1) {
                float gh_dot = warp_sum32((i < N_DIM) ? (h * my_wgh) : 0.0f);
                float mh_dot = warp_sum32((i < N_DIM) ? (h * my_wmh) : 0.0f);
                float gate = dev_sigmoid(gh_dot + ((tp < 2) ? gx_p2 : 0.0f) + s_bgate);
                float mod = tanhf(mh_dot + ((tp < 2) ? mx_p2 : 0.0f) + s_bmod);
                float err = gate * (comp_c * s_eta * mod * (my_alpha * h + my_om_alpha * h_bar) - fast_cur);
                if (i < N_DIM) {
                    #pragma unroll
                    for (int j = 0; j < N_DIM; ++j) frow[j] = fmaf(err, sKey[j], frow[j]);
                }
            }
#endif
        }

        // --- Sample 2nd-step action a2 ---
        if (i < N_DIM) sH[i] = h;
        __syncwarp();
        if (i == 0) {
            float lg[ACTION_DIM];
            float mx_l = -1e30f;
            for (int a = 0; a < ACTION_DIM; ++a) {
                float v = LOGIT_CAP_VAL * tanhf((s_gain * sH[sInvAct[a]]) / LOGIT_CAP_VAL);
                lg[a] = v;
                if (v > mx_l) mx_l = v;
            }
            int chosen = 0;
            if (deterministic) {
                float best_l = lg[0];
                for (int a = 1; a < ACTION_DIM; ++a) {
                    if (lg[a] > best_l) { best_l = lg[a]; chosen = a; }
                }
            } else {
                float ex[ACTION_DIM], esum = 0.0f;
                for (int a = 0; a < ACTION_DIM; ++a) { ex[a] = expf(lg[a] - mx_l); esum += ex[a]; }
                float inv_e = 1.0f / esum;
                float u2 = draws2[lv];
                float cdf = 0.0f;
                for (int a = 0; a < ACTION_DIM - 1; ++a) {
                    cdf += ex[a] * inv_e;
                    if (u2 >= cdf) chosen += 1;
                }
            }
            int tbest = 0;
            if (mode_code == 0) {
                int b0 = best_ctx[lv * 2 + 0];
                int b1 = best_ctx[lv * 2 + 1];
                tbest = (z_t == 0) ? b0 : b1;
                if (visit >= 2 && b0 != b1) {
                    l_opp_cnt += 1.0f;
                    if (chosen == tbest) l_opp_hits += 1.0f;
                }
            } else {
                tbest = z_t ^ c2_t;
            }
            float hit = (chosen == tbest) ? 1.0f : 0.0f;
            float r_door = 2.0f * hit - 1.0f;
            sA2 = chosen;
            sRDoor = r_door;
            l_acc_sum += hit;
            l_net_sum += r_door - probe_cost * is_probe - tv_cost * is_tv;
        }
        __syncwarp();

        int a2 = sA2;
        int phys_a2 = sInvAct[a2];
        float r_door = sRDoor;

#if PLASTIC && DOPAMINE_GATED
        if (ablate_code != 1) {
            float ahb = KEY_IS_RELU ? fmaxf(h_bar, 0.0f) : h_bar;
            float hb_nsq = warp_sum32((i < N_DIM) ? (ahb * ahb) : 0.0f);
            ke = (i < N_DIM) ? (ahb * rsqrtf(hb_nsq + EPS_VAL)) : 0.0f;
            float neg_eff = -1.0f / (float)(ACTION_DIM - 1);
            for (int m = 0; m < ACTION_DIM; ++m) {
                ep_val[m] = ((m == phys_a2) ? 1.0f : neg_eff) * sNmEff[m];
            }
        }
#endif

        // --- Segment 4: feedback (6 ticks: 2 echo + 2 taste/dopamine + 2 settle) ---
        if (i < PORTS_DIM) {
            int raw_p = sPerm[i];
            sXVec[i] = (raw_p < P_EXT) ? sEcho[a2][raw_p] : 0.0f;
        }
        __syncwarp();
        float ux_e = 0.0f;
        int t_slot = (r_door > 0.0f) ? sTasteSlot0 : sTasteSlot1;
        float ux_t = (i < N_DIM) ? sU[i][t_slot] : 0.0f;
        if (i < N_DIM) {
            #pragma unroll
            for (int q = 0; q < PORTS_DIM; ++q) ux_e = fmaf(sU[i][q], sXVec[q], ux_e);
        }
#if PLASTIC && !DOPAMINE_GATED
        float gx_e = warp_sum32((i < PORTS_DIM) ? (sWgx[i] * sXVec[i]) : 0.0f);
        float mx_e = warp_sum32((i < PORTS_DIM) ? (sWmx[i] * sXVec[i]) : 0.0f);
        float gx_t = sWgx[t_slot], mx_t = sWmx[t_slot];
#endif
        for (int tf = 0; tf < 6; ++tf) {
            if (i < N_DIM) sH[i] = h;
            __syncwarp();
            float wh = 0.0f;
            if (i < N_DIM) {
                #pragma unroll
                for (int j = 0; j < N_DIM; ++j) wh = fmaf(wrow[j], sH[j], wh);
            }
            float fast_cur = 0.0f;
#if PLASTIC && DOPAMINE_GATED
            float a = KEY_IS_RELU ? fmaxf(h, 0.0f) : h;
            for (int m = 0; m < ACTION_DIM; ++m) {
                float fc = warp_sum32((i < N_DIM) ? (f_act[m] * a) : 0.0f);
                if (i == m) fast_cur = fc;
            }
            if (ablate_code != 1) {
                float nsq = warp_sum32((i < N_DIM) ? (a * a) : 0.0f);
                fast_cur *= rsqrtf(nsq + EPS_VAL);
            } else {
                fast_cur = 0.0f;
            }
#elif PLASTIC && !DOPAMINE_GATED
            float a = KEY_IS_RELU ? fmaxf(h, 0.0f) : h;
            float nsq = warp_sum32((i < N_DIM) ? (a * a) : 0.0f);
            float inv = rsqrtf(nsq + EPS_VAL);
            if (i < N_DIM) sKey[i] = a * inv;
            __syncwarp();
            float comp_c = sqrtf(nsq + EXP_CLAMP_EPS) * inv;
            if (ablate_code != 1 && i < N_DIM) {
                #pragma unroll
                for (int j = 0; j < N_DIM; ++j) fast_cur = fmaf(frow[j], sKey[j], fast_cur);
            }
#endif
            bool is_dop = (tf == 2 || tf == 3);
            float ux = (tf < 2) ? ux_e : (is_dop ? ux_t : 0.0f);
            h = (i < N_DIM) ? ((my_om_tau * h + my_tau * tanhf(wh + fast_cur + ux + my_b)) * my_nm) : 0.0f;
#if PLASTIC && DOPAMINE_GATED
            h_bar = (i < N_DIM) ? ((my_lam * h_bar + my_om_lam * h) * my_nm) : 0.0f;
            if (ablate_code != 1) {
                for (int m = 0; m < ACTION_DIM; ++m) ep_val[m] *= sGammaE[m];
                if (is_dop) {
                    float gh_dot = warp_sum32((i < N_DIM) ? (h * my_wgh) : 0.0f);
                    float r_abs = fabsf(r_door);
                    float gate = r_abs * dev_sigmoid(gh_dot + s_bgate);
                    for (int m = 0; m < ACTION_DIM; ++m) {
                        float fke = warp_sum32((i < N_DIM) ? (f_act[m] * ke) : 0.0f);
                        float err = gate * (s_eta * r_door * ep_val[m] - fke);
                        f_act[m] = fmaf(err, ke, f_act[m]);
                        ep_val[m] *= (1.0f - gate);
                    }
                }
            }
#elif PLASTIC && !DOPAMINE_GATED
            h_bar = (i < N_DIM) ? ((my_lam * h_bar + my_om_lam * h) * my_nm) : 0.0f;
            if (ablate_code != 1) {
                float gx = (tf < 2) ? gx_e : (is_dop ? gx_t : 0.0f);
                float mx = (tf < 2) ? mx_e : (is_dop ? mx_t : 0.0f);
                float gh_dot = warp_sum32((i < N_DIM) ? (h * my_wgh) : 0.0f);
                float mh_dot = warp_sum32((i < N_DIM) ? (h * my_wmh) : 0.0f);
                float gate = dev_sigmoid(gh_dot + gx + s_bgate);
                float mod = tanhf(mh_dot + mx + s_bmod);
                float err = gate * (comp_c * s_eta * mod * (my_alpha * h + my_om_alpha * h_bar) - fast_cur);
                if (i < N_DIM) {
                    #pragma unroll
                    for (int j = 0; j < N_DIM; ++j) frow[j] = fmaf(err, sKey[j], frow[j]);
                }
            }
#endif
        }
    }

    // Per-port sensory variance Var_t(y_t) over visits, summed across all PORTS_DIM physical ports
    float y_var_port = 0.0f;
    if (i < PORTS_DIM) {
        float inv_v = 1.0f / (float)V;
        float ym = sYSum[i] * inv_v;
        y_var_port = fmaxf(0.0f, sYSqSum[i] * inv_v - ym * ym);
    }
    float l_svar = warp_sum32(y_var_port);

#if PLASTIC
    float f_sq = 0.0f;
    if (out_mean_fnorm && ablate_code != 1 && i < N_DIM) {
#if DOPAMINE_GATED
        for (int m = 0; m < ACTION_DIM; ++m) f_sq += f_act[m] * f_act[m];
#else
        for (int j = 0; j < N_DIM; ++j) f_sq = fmaf(frow[j], frow[j], f_sq);
#endif
    }
    float f_tot = warp_sum32(f_sq);
    if (i == 0 && out_mean_fnorm && ablate_code != 1) {
        atomicAdd(&out_mean_fnorm[k], sqrtf(fmaxf(f_tot, 0.0f)) / (float)L);
    }
#endif

    if (i == 0) {
        float inv_lv = 1.0f / (float)(L * V);
        atomicAdd(&out_net_return[k], l_net_sum * inv_lv);
        atomicAdd(&out_acc[k], l_acc_sum * inv_lv);
        atomicAdd(&out_opp_hits[k], l_opp_hits);
        atomicAdd(&out_opp_cnt[k], l_opp_cnt);
        atomicAdd(&out_probe_rate[k], l_probe_sum * inv_lv);
        atomicAdd(&out_tv_rate[k], l_tv_sum * inv_lv);
        atomicAdd(&out_sens_var[k], l_svar / (float)L);
        for (int a = 0; a < ACTION_DIM; ++a) {
            atomicAdd(&out_lp_act[k * ACTION_DIM + a], sLpAct[a] * inv_lv);
        }
        atomicAdd(&out_pred_err[k], l_err_sum * inv_lv);
    }
}
"""
    return (header + body).encode("utf8")


def cuda_noisy_tv_available(
    device: torch.device | str | None = None,
    width: int = 16,
    ports_dim: int = 16,
    action_dim: int = 4,
) -> bool:
    if not torch.cuda.is_available() or not (4 <= int(width) <= 32):
        return False
    dev = torch.device("cuda" if device is None else device)
    if dev.type != "cuda":
        return False
    try:
        _get_nvrtc_backend().get_noisy_tv_function(dev, int(width), int(ports_dim), int(action_dim), 1, 1, 1)
        return True
    except Exception:
        return False


class FusedNoisyTVInquiryRunner:
    """Register-resident NVRTC runner for V3 Pillar 2 Noisy-TV active inquiry & online LP predictor."""

    def __init__(
        self,
        width: int,
        k_pop: int,
        *,
        ports_dim: int = 16,
        action_dim: int = 4,
        key_mode: str = "relu",
        plastic: bool = True,
        dopamine_gated: bool = True,
        device: torch.device,
    ) -> None:
        self.width = int(width)
        self.ports_dim = int(ports_dim)
        self.action_dim = int(action_dim)
        self.k_pop = int(k_pop)
        self.key_is_relu = 1 if key_mode == "relu" else 0
        self.plastic = 1 if plastic else 0
        self.dopamine_gated = 1 if dopamine_gated else 0
        self.device = torch.device(device)
        self.backend = _get_nvrtc_backend()
        _, self.fn_ntv = self.backend.get_noisy_tv_function(
            self.device, self.width, self.ports_dim, self.action_dim, self.key_is_relu, self.plastic, self.dopamine_gated
        )
        dev = self.device
        self.out_net_return = torch.zeros((self.k_pop,), device=dev, dtype=torch.float32)
        self.out_acc = torch.zeros((self.k_pop,), device=dev, dtype=torch.float32)
        self.out_opp_hits = torch.zeros((self.k_pop,), device=dev, dtype=torch.float32)
        self.out_opp_cnt = torch.zeros((self.k_pop,), device=dev, dtype=torch.float32)
        self.out_probe_rate = torch.zeros((self.k_pop,), device=dev, dtype=torch.float32)
        self.out_tv_rate = torch.zeros((self.k_pop,), device=dev, dtype=torch.float32)
        self.out_sens_var = torch.zeros((self.k_pop,), device=dev, dtype=torch.float32)
        self.out_lp_act = torch.zeros((self.k_pop, self.action_dim), device=dev, dtype=torch.float32)
        self.out_pred_err = torch.zeros((self.k_pop,), device=dev, dtype=torch.float32)
        self.out_mean_fnorm = torch.zeros((self.k_pop,), device=dev, dtype=torch.float32)

    def zero_buffers(self, cur_k: int) -> None:
        self.out_net_return[:cur_k].zero_()
        self.out_acc[:cur_k].zero_()
        self.out_opp_hits[:cur_k].zero_()
        self.out_opp_cnt[:cur_k].zero_()
        self.out_probe_rate[:cur_k].zero_()
        self.out_tv_rate[:cur_k].zero_()
        self.out_sens_var[:cur_k].zero_()
        self.out_lp_act[:cur_k].zero_()
        self.out_pred_err[:cur_k].zero_()
        self.out_mean_fnorm[:cur_k].zero_()

    @torch.no_grad()
    def run(
        self,
        cached: tuple[torch.Tensor, ...],
        *,
        prompt_q: torch.Tensor,
        v_cal: torch.Tensor,
        clue_z: torch.Tensor,
        cue2: torch.Tensor,
        echo: torch.Tensor,
        tv_noise: torch.Tensor,
        pi_life: torch.Tensor,
        q_seq: torch.Tensor,
        z_seq: torch.Tensor,
        c2_seq: torch.Tensor,
        best_ctx: torch.Tensor | None,
        draws1: torch.Tensor,
        draws2: torch.Tensor,
        probe_cost: float,
        tv_cost: float,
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
            self.out_tv_rate = torch.zeros((cur_k,), device=dev, dtype=torch.float32)
            self.out_sens_var = torch.zeros((cur_k,), device=dev, dtype=torch.float32)
            self.out_lp_act = torch.zeros((cur_k, self.action_dim), device=dev, dtype=torch.float32)
            self.out_pred_err = torch.zeros((cur_k,), device=dev, dtype=torch.float32)
            self.out_mean_fnorm = torch.zeros((cur_k,), device=dev, dtype=torch.float32)
        if zero_outputs:
            self.zero_buffers(cur_k)

        perm_p = port_perm.to(device=dev, dtype=torch.int32).contiguous() if port_perm is not None else None
        perm_a = action_perm.to(device=dev, dtype=torch.int32).contiguous() if action_perm is not None else None
        pq_c = prompt_q.to(device=dev, dtype=torch.float32).contiguous()
        vc_c = v_cal.to(device=dev, dtype=torch.float32).contiguous()
        cz_c = clue_z.to(device=dev, dtype=torch.float32).contiguous()
        c2_c = cue2.to(device=dev, dtype=torch.float32).contiguous()
        ec_c = echo.to(device=dev, dtype=torch.float32).contiguous()
        tv_c = tv_noise.to(device=dev, dtype=torch.float32).contiguous()
        pi_i32 = pi_life.to(device=dev, dtype=torch.int32).contiguous()
        q_i32 = q_seq.to(device=dev, dtype=torch.int32).contiguous()
        z_i32 = z_seq.to(device=dev, dtype=torch.int32).contiguous()
        c2_i32 = c2_seq.to(device=dev, dtype=torch.int32).contiguous()
        b_i32 = best_ctx.to(device=dev, dtype=torch.int32).contiguous() if best_ctx is not None else None
        d1_f = draws1.to(device=dev, dtype=torch.float32).contiguous()
        d2_f = draws2.to(device=dev, dtype=torch.float32).contiguous()

        lives, visits = int(q_i32.shape[0]), int(q_i32.shape[1])
        mode_code = 0 if mode == "context_reversal" else 1
        ablate_code = 0 if ablate is None else (1 if ablate == "zero_F" else 2)

        c_args = [
            *[ctypes.c_uint64(t.data_ptr()) for t in params],
            ctypes.c_uint64(perm_p.data_ptr() if perm_p is not None else 0),
            ctypes.c_uint64(perm_a.data_ptr() if perm_a is not None else 0),
            ctypes.c_uint64(pq_c.data_ptr()),
            ctypes.c_uint64(vc_c.data_ptr()),
            ctypes.c_uint64(cz_c.data_ptr()),
            ctypes.c_uint64(c2_c.data_ptr()),
            ctypes.c_uint64(ec_c.data_ptr()),
            ctypes.c_uint64(tv_c.data_ptr()),
            ctypes.c_uint64(pi_i32.data_ptr()),
            ctypes.c_uint64(q_i32.data_ptr()),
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
            ctypes.c_uint64(self.out_tv_rate.data_ptr()),
            ctypes.c_uint64(self.out_sens_var.data_ptr()),
            ctypes.c_uint64(self.out_lp_act.data_ptr()),
            ctypes.c_uint64(self.out_pred_err.data_ptr()),
            ctypes.c_uint64(self.out_mean_fnorm.data_ptr() if collect_fnorm else 0),
            ctypes.c_float(float(probe_cost)),
            ctypes.c_float(float(tv_cost)),
            ctypes.c_float(float(cue2_scale)),
            ctypes.c_int(mode_code),
            ctypes.c_int(lives),
            ctypes.c_int(visits),
            ctypes.c_int(1 if deterministic else 0),
            ctypes.c_int(ablate_code),
        ]
        _launch(self.backend, self.fn_ntv, (lives, cur_k, 1), (32, 1, 1), c_args, dev)

        opp_acc = self.out_opp_hits[:cur_k] / self.out_opp_cnt[:cur_k].clamp_min(1.0)
        lp_act = self.out_lp_act[:cur_k]
        out = {
            "net_return": self.out_net_return[:cur_k],
            "acc": self.out_acc[:cur_k],
            "opp_acc": opp_acc,
            "probe_rate": self.out_probe_rate[:cur_k],
            "tv_rate": self.out_tv_rate[:cur_k],
            "sens_var": self.out_sens_var[:cur_k],
            "lp_score": lp_act.sum(dim=-1),
            "lp_pos": torch.clamp_min(lp_act, 0.0).sum(dim=-1),
            "pred_err": self.out_pred_err[:cur_k],
        }
        if collect_fnorm:
            out["mean_F_norm"] = self.out_mean_fnorm[:cur_k]
        return out


class FusedNoisyTVNESRunner:
    """Zero-sync GPU Rank-NES engine pairing `scatter` + `FusedNoisyTVInquiryRunner` + `rank_adam_step`."""

    def __init__(
        self,
        width: int,
        k_pop: int,
        *,
        ports_dim: int = 16,
        action_dim: int = 4,
        key_mode: str = "relu",
        plastic: bool = True,
        dopamine_gated: bool = True,
        seed: int = 0,
        device: torch.device,
    ) -> None:
        if k_pop > 1024 or k_pop % 2 != 0:
            raise ValueError(f"FusedNoisyTVNESRunner requires even k_pop <= 1024, got {k_pop}")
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
        self.rollout = FusedNoisyTVInquiryRunner(
            self.width,
            self.k_pop,
            ports_dim=self.ports_dim,
            action_dim=self.action_dim,
            key_mode=key_mode,
            plastic=plastic,
            dopamine_gated=dopamine_gated,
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


def _sequence_trace_kernel_source(
    n_dim: int = 16,
    ports_dim: int = 16,
    action_dim: int = 2,
    horizon: int = 3,
    key_is_relu: int = 1,
    plastic: int = 1,
    dopamine_gated: int = 1,
    multi_step_trace: int = 1,
) -> bytes:
    """Single-warp NVRTC kernel for H-step delayed-reward sequence reversal with bounded matrix trace (E, C_k)."""
    if not 2 <= n_dim <= 32:
        raise ValueError(f"n_dim must satisfy 2 <= n_dim <= 32, got {n_dim}")
    if not 10 <= ports_dim <= 32:
        raise ValueError(f"ports_dim must satisfy 10 <= ports_dim <= 32, got {ports_dim}")
    if action_dim != 2:
        raise ValueError(f"sequence kernel currently specializes action_dim == 2, got {action_dim}")
    if not 1 <= horizon <= 6:
        raise ValueError(f"horizon must satisfy 1 <= horizon <= 6, got {horizon}")
    p_ext = int(ports_dim) - 2
    header = f"""
#define N_DIM {int(n_dim)}
#define PORTS_DIM {int(ports_dim)}
#define P_EXT {p_ext}
#define ACTION_DIM {int(action_dim)}
#define HORIZON {int(horizon)}
#define KEY_IS_RELU {int(key_is_relu)}
#define PLASTIC {int(plastic)}
#define DOPAMINE_GATED {int(dopamine_gated)}
#define MULTI_STEP_TRACE {int(multi_step_trace)}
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

    body = r"""
extern "C" __global__ void fused_sequence_trace_rollout(
    const float* __restrict__ w_eff,         // (K, N, N)
    const float* __restrict__ u_eff,         // (K, N, PORTS_DIM)
    const float* __restrict__ b,             // (K, N)
    const float* __restrict__ tau,           // (K, N)
    const float* __restrict__ lam,           // (K, N)
    const float* __restrict__ alpha,         // (K, N)
    const float* __restrict__ eta,           // (K,)
    const float* __restrict__ gain,          // (K,)
    const float* __restrict__ nm,            // (K, N)
    const float* __restrict__ w_gate_h,      // (K, N)
    const float* __restrict__ w_gate_x,      // (K, PORTS_DIM)
    const float* __restrict__ b_gate,        // (K,)
    const float* __restrict__ w_mod_h,       // (K, N)
    const float* __restrict__ w_mod_x,       // (K, PORTS_DIM)
    const float* __restrict__ b_mod,         // (K,)
    const int*   __restrict__ port_perm,     // (PORTS_DIM,) or nullptr
    const int*   __restrict__ action_perm,   // (ACTION_DIM,) or nullptr
    const float* __restrict__ step_ctx_cue,  // (2, HORIZON, P_EXT)
    const float* __restrict__ echo,          // (ACTION_DIM, P_EXT)
    const int*   __restrict__ ctx_seq,       // (L, V)
    const int*   __restrict__ targets,       // (L, V, 2, HORIZON)
    const int*   __restrict__ flip_v,        // (L,)
    const int*   __restrict__ flip_ctx,      // (L,)
    const float* __restrict__ draws,         // (L, V, HORIZON)
    float*       __restrict__ out_return,    // (K,) zero-init
    float*       __restrict__ out_step_hits, // (K, HORIZON) zero-init
    float*       __restrict__ out_opp_hits,  // (K, HORIZON) zero-init
    float*       __restrict__ out_opp_cnt,   // (K, HORIZON) zero-init
    float*       __restrict__ out_exact_seq, // (K,) zero-init
    float*       __restrict__ out_pf_exact,  // (K,) zero-init
    float*       __restrict__ out_pf_cnt,    // (K,) zero-init
    float*       __restrict__ out_het_exact, // (K,) zero-init
    float*       __restrict__ out_het_cnt,   // (K,) zero-init
    float*       __restrict__ out_fnorm,     // (K,) or nullptr
    int L, int V, int deterministic, int ablate_code
) {
    int l = (int)blockIdx.x;
    int k = (int)blockIdx.y;
    if (l >= L) return;
    int i = (int)threadIdx.x; // 0..31 (one full warp)

    __shared__ float sU[N_DIM][PORTS_DIM];
    __shared__ float sH[N_DIM];
    __shared__ float sCk[N_DIM][N_DIM];
    __shared__ float sF[ACTION_DIM][N_DIM];
    __shared__ float sKNow[N_DIM];
    __shared__ float sCue[2][HORIZON][P_EXT];
    __shared__ float sEcho[ACTION_DIM][P_EXT];
    __shared__ float sXVec[PORTS_DIM];
    __shared__ int   sPerm[PORTS_DIM];
    __shared__ int   sActPerm[ACTION_DIM];
    __shared__ int   sInvAct[ACTION_DIM];
    __shared__ float sNmEff[ACTION_DIM];
    __shared__ float s_eta, s_gain, s_bgate, s_bmod, s_gamma_c;
    __shared__ int   sA, sTasteSlot0, sTasteSlot1, sFlipV, sFlipCtx;
    __shared__ float sRTerm;
    __shared__ int   sActs[HORIZON];
    __shared__ float sStepHits[HORIZON];
    __shared__ float sOppHits[HORIZON];
    __shared__ float sOppCnt[HORIZON];
#if PLASTIC && !DOPAMINE_GATED
    __shared__ float sKey[N_DIM];
    __shared__ float sWgx[PORTS_DIM];
    __shared__ float sWmx[PORTS_DIM];
#endif

    for (int idx = i; idx < N_DIM * PORTS_DIM; idx += 32) {
        int r = idx / PORTS_DIM, c = idx % PORTS_DIM;
        sU[r][c] = u_eff[(k * N_DIM + r) * PORTS_DIM + c];
    }
    for (int idx = i; idx < N_DIM * N_DIM; idx += 32) {
        sCk[idx / N_DIM][idx % N_DIM] = 0.0f;
    }
    for (int idx = i; idx < 2 * HORIZON * P_EXT; idx += 32) {
        int c = idx / (HORIZON * P_EXT);
        int rem = idx % (HORIZON * P_EXT);
        sCue[c][rem / P_EXT][rem % P_EXT] = step_ctx_cue[idx];
    }
    for (int idx = i; idx < ACTION_DIM * P_EXT; idx += 32) {
        sEcho[idx / P_EXT][idx % P_EXT] = echo[idx];
    }
    if (i < ACTION_DIM) {
        sActPerm[i] = action_perm ? action_perm[i] : i;
        sNmEff[i] = nm[k * N_DIM + i];
    }
    if (i < HORIZON) {
        sStepHits[i] = 0.0f;
        sOppHits[i] = 0.0f;
        sOppCnt[i] = 0.0f;
    }
    if (i < PORTS_DIM) {
        sPerm[i] = port_perm ? port_perm[i] : i;
#if PLASTIC && !DOPAMINE_GATED
        sWgx[i] = w_gate_x[k * PORTS_DIM + i];
        sWmx[i] = w_mod_x[k * PORTS_DIM + i];
#endif
    }
    if (i == 0) {
        s_eta = eta[k];
        s_gain = gain[k];
        s_bgate = b_gate[k];
        s_bmod = b_mod[k];
        float a0 = alpha[k * N_DIM + 0];
        float a1 = alpha[k * N_DIM + 1];
        s_gamma_c = 0.5f * ((0.88f + 0.118f * a0) + (0.88f + 0.118f * a1));
        sFlipV = flip_v[l];
        sFlipCtx = flip_ctx[l];
    }
    __syncwarp();

    if (i == 0) {
        for (int a = 0; a < ACTION_DIM; ++a) sInvAct[sActPerm[a]] = a;
        for (int q = 0; q < PORTS_DIM; ++q) {
            if (sPerm[q] == P_EXT) sTasteSlot0 = q;
            else if (sPerm[q] == P_EXT + 1) sTasteSlot1 = q;
        }
    }
    __syncwarp();

    float wrow[N_DIM];
    for (int j = 0; j < N_DIM; ++j) {
        wrow[j] = (i < N_DIM) ? w_eff[(k * N_DIM + i) * N_DIM + j] : 0.0f;
    }
    int ok = k * N_DIM + i;
    float my_tau = (i < N_DIM) ? tau[ok] : 0.0f;
    float my_om_tau = (i < N_DIM) ? (1.0f - my_tau) : 0.0f;
    float my_nm = (i < N_DIM) ? nm[ok] : 0.0f;
    float my_b = (i < N_DIM) ? b[ok] : 0.0f;
#if PLASTIC
    float my_lam = (i < N_DIM) ? lam[ok] : 0.0f;
    float my_om_lam = (i < N_DIM) ? (1.0f - my_lam) : 0.0f;
    float my_wgh = (i < N_DIM) ? w_gate_h[ok] : 0.0f;
    float my_gamma_c = s_gamma_c;
#endif
#if PLASTIC && DOPAMINE_GATED
    float h_bar = 0.0f;
    float f_act0 = 0.0f, f_act1 = 0.0f;
    float e_tr0 = 0.0f, e_tr1 = 0.0f;
#elif PLASTIC && !DOPAMINE_GATED
    float h_bar = 0.0f;
    float my_alpha = (i < N_DIM) ? alpha[ok] : 0.0f;
    float my_om_alpha = (i < N_DIM) ? (1.0f - my_alpha) : 0.0f;
    float my_wmh = (i < N_DIM) ? w_mod_h[ok] : 0.0f;
    float frow[N_DIM];
    for (int j = 0; j < N_DIM; ++j) frow[j] = 0.0f;
#endif

    float h = 0.0f;
    float l_ret_sum = 0.0f, l_exact_sum = 0.0f, l_pf_exact = 0.0f, l_pf_cnt = 0.0f, l_het_exact = 0.0f, l_het_cnt = 0.0f;

    for (int visit = 0; visit < V; ++visit) {
        if (ablate_code == 2) {
            h = 0.0f;
#if PLASTIC
            h_bar = 0.0f;
#endif
        }
        int lv = l * V + visit;
        int ctx = ctx_seq[lv];

        for (int s = 0; s < HORIZON; ++s) {
            // --- Prompt segment (4 ticks: 2 cue + 2 silent) ---
            if (i < PORTS_DIM) {
                int raw_p = sPerm[i];
                sXVec[i] = (raw_p < P_EXT) ? sCue[ctx][s][raw_p] : 0.0f;
            }
            __syncwarp();
            float ux_p = 0.0f;
            if (i < N_DIM) {
                #pragma unroll
                for (int q = 0; q < PORTS_DIM; ++q) ux_p = fmaf(sU[i][q], sXVec[q], ux_p);
            }
#if PLASTIC && !DOPAMINE_GATED
            float gx_p = warp_sum32((i < PORTS_DIM) ? (sWgx[i] * sXVec[i]) : 0.0f);
            float mx_p = warp_sum32((i < PORTS_DIM) ? (sWmx[i] * sXVec[i]) : 0.0f);
#endif
            for (int tp = 0; tp < 4; ++tp) {
                if (i < N_DIM) sH[i] = h;
                __syncwarp();
                float wh = 0.0f;
                if (i < N_DIM) {
                    #pragma unroll
                    for (int j = 0; j < N_DIM; ++j) wh = fmaf(wrow[j], sH[j], wh);
                }
                float fast_cur = 0.0f;
#if PLASTIC && DOPAMINE_GATED
                float a = KEY_IS_RELU ? fmaxf(h, 0.0f) : h;
                float fc0 = warp_sum32((i < N_DIM) ? (f_act0 * a) : 0.0f);
                float fc1 = warp_sum32((i < N_DIM) ? (f_act1 * a) : 0.0f);
                if (ablate_code != 1) {
                    float nsq = warp_sum32((i < N_DIM) ? (a * a) : 0.0f);
                    float inv = rsqrtf(nsq + EPS_VAL);
                    if (i == 0) fast_cur = fc0 * inv;
                    else if (i == 1) fast_cur = fc1 * inv;
                }
#elif PLASTIC && !DOPAMINE_GATED
                float a = KEY_IS_RELU ? fmaxf(h, 0.0f) : h;
                float nsq = warp_sum32((i < N_DIM) ? (a * a) : 0.0f);
                float inv = rsqrtf(nsq + EPS_VAL);
                if (i < N_DIM) sKey[i] = a * inv;
                __syncwarp();
                float comp_c = sqrtf(nsq + EXP_CLAMP_EPS) * inv;
                if (ablate_code != 1 && i < N_DIM) {
                    #pragma unroll
                    for (int j = 0; j < N_DIM; ++j) fast_cur = fmaf(frow[j], sKey[j], fast_cur);
                }
#endif
                float ux = (tp < 2) ? ux_p : 0.0f;
                h = (i < N_DIM) ? ((my_om_tau * h + my_tau * tanhf(wh + fast_cur + ux + my_b)) * my_nm) : 0.0f;
#if PLASTIC && DOPAMINE_GATED
                h_bar = (i < N_DIM) ? ((my_lam * h_bar + my_om_lam * h) * my_nm) : 0.0f;
                if (ablate_code != 1) {
                    e_tr0 *= my_gamma_c;
                    e_tr1 *= my_gamma_c;
                    if (i < N_DIM) {
                        #pragma unroll
                        for (int j = 0; j < N_DIM; ++j) sCk[i][j] *= my_gamma_c;
                    }
                    __syncwarp();
                }
#elif PLASTIC && !DOPAMINE_GATED
                h_bar = (i < N_DIM) ? ((my_lam * h_bar + my_om_lam * h) * my_nm) : 0.0f;
                if (ablate_code != 1) {
                    float gh_dot = warp_sum32((i < N_DIM) ? (h * my_wgh) : 0.0f);
                    float mh_dot = warp_sum32((i < N_DIM) ? (h * my_wmh) : 0.0f);
                    float gate = dev_sigmoid(gh_dot + ((tp < 2) ? gx_p : 0.0f) + s_bgate);
                    float mod = tanhf(mh_dot + ((tp < 2) ? mx_p : 0.0f) + s_bmod);
                    float err = gate * (comp_c * s_eta * mod * (my_alpha * h + my_om_alpha * h_bar) - fast_cur);
                    if (i < N_DIM) {
                        #pragma unroll
                        for (int j = 0; j < N_DIM; ++j) frow[j] = fmaf(err, sKey[j], frow[j]);
                    }
                }
#endif
            }

            // --- Action decision a_s in {0, 1} ---
            if (i < N_DIM) sH[i] = h;
            __syncwarp();
            if (i == 0) {
                float lg0 = LOGIT_CAP_VAL * tanhf((s_gain * sH[sInvAct[0]]) / LOGIT_CAP_VAL);
                float lg1 = LOGIT_CAP_VAL * tanhf((s_gain * sH[sInvAct[1]]) / LOGIT_CAP_VAL);
                int chosen;
                if (deterministic) {
                    chosen = (lg1 > lg0) ? 1 : 0;
                } else {
                    float p1 = dev_sigmoid(lg1 - lg0);
                    float d_val = draws[lv * HORIZON + s];
                    chosen = (d_val >= (1.0f - p1)) ? 1 : 0;
                }
                sA = chosen;
                sActs[s] = chosen;
            }
            __syncwarp();
            int a_s = sA;
            int phys_a = sInvAct[a_s];

#if PLASTIC && DOPAMINE_GATED
            if (ablate_code != 1) {
                float ahb = KEY_IS_RELU ? fmaxf(h_bar, 0.0f) : h_bar;
                float hb_nsq = warp_sum32((i < N_DIM) ? (ahb * ahb) : 0.0f);
                float k_i = (i < N_DIM) ? (ahb * rsqrtf(hb_nsq + EPS_VAL)) : 0.0f;
                if (i < N_DIM) sKNow[i] = k_i;
                __syncwarp();
                float eff0 = ((phys_a == 0) ? 1.0f : -1.0f) * sNmEff[0];
                float eff1 = ((phys_a == 1) ? 1.0f : -1.0f) * sNmEff[1];
#if MULTI_STEP_TRACE
                e_tr0 += eff0 * k_i;
                e_tr1 += eff1 * k_i;
                if (i < N_DIM) {
                    #pragma unroll
                    for (int j = 0; j < N_DIM; ++j) sCk[i][j] = fmaf(k_i, sKNow[j], sCk[i][j]);
                }
#else
                e_tr0 = eff0 * k_i;
                e_tr1 = eff1 * k_i;
                if (i < N_DIM) {
                    #pragma unroll
                    for (int j = 0; j < N_DIM; ++j) sCk[i][j] = k_i * sKNow[j];
                }
#endif
                __syncwarp();
            }
#endif

            if (s < HORIZON - 1) {
                // --- Inter-step echo transition (4 ticks: 2 echo + 2 silent, ZERO dopamine/taste) ---
                if (i < PORTS_DIM) {
                    int raw_p = sPerm[i];
                    sXVec[i] = (raw_p < P_EXT) ? sEcho[a_s][raw_p] : 0.0f;
                }
                __syncwarp();
                float ux_e = 0.0f;
                if (i < N_DIM) {
                    #pragma unroll
                    for (int q = 0; q < PORTS_DIM; ++q) ux_e = fmaf(sU[i][q], sXVec[q], ux_e);
                }
#if PLASTIC && !DOPAMINE_GATED
                float gx_e = warp_sum32((i < PORTS_DIM) ? (sWgx[i] * sXVec[i]) : 0.0f);
                float mx_e = warp_sum32((i < PORTS_DIM) ? (sWmx[i] * sXVec[i]) : 0.0f);
#endif
                for (int tt = 0; tt < 4; ++tt) {
                    if (i < N_DIM) sH[i] = h;
                    __syncwarp();
                    float wh = 0.0f;
                    if (i < N_DIM) {
                        #pragma unroll
                        for (int j = 0; j < N_DIM; ++j) wh = fmaf(wrow[j], sH[j], wh);
                    }
                    float fast_cur = 0.0f;
#if PLASTIC && DOPAMINE_GATED
                    float a = KEY_IS_RELU ? fmaxf(h, 0.0f) : h;
                    float fc0 = warp_sum32((i < N_DIM) ? (f_act0 * a) : 0.0f);
                    float fc1 = warp_sum32((i < N_DIM) ? (f_act1 * a) : 0.0f);
                    if (ablate_code != 1) {
                        float nsq = warp_sum32((i < N_DIM) ? (a * a) : 0.0f);
                        float inv = rsqrtf(nsq + EPS_VAL);
                        if (i == 0) fast_cur = fc0 * inv;
                        else if (i == 1) fast_cur = fc1 * inv;
                    }
#elif PLASTIC && !DOPAMINE_GATED
                    float a = KEY_IS_RELU ? fmaxf(h, 0.0f) : h;
                    float nsq = warp_sum32((i < N_DIM) ? (a * a) : 0.0f);
                    float inv = rsqrtf(nsq + EPS_VAL);
                    if (i < N_DIM) sKey[i] = a * inv;
                    __syncwarp();
                    float comp_c = sqrtf(nsq + EXP_CLAMP_EPS) * inv;
                    if (ablate_code != 1 && i < N_DIM) {
                        #pragma unroll
                        for (int j = 0; j < N_DIM; ++j) fast_cur = fmaf(frow[j], sKey[j], fast_cur);
                    }
#endif
                    float ux = (tt < 2) ? ux_e : 0.0f;
                    h = (i < N_DIM) ? ((my_om_tau * h + my_tau * tanhf(wh + fast_cur + ux + my_b)) * my_nm) : 0.0f;
#if PLASTIC && DOPAMINE_GATED
                    h_bar = (i < N_DIM) ? ((my_lam * h_bar + my_om_lam * h) * my_nm) : 0.0f;
                    if (ablate_code != 1) {
                        e_tr0 *= my_gamma_c;
                        e_tr1 *= my_gamma_c;
                        if (i < N_DIM) {
                            #pragma unroll
                            for (int j = 0; j < N_DIM; ++j) sCk[i][j] *= my_gamma_c;
                        }
                        __syncwarp();
                    }
#elif PLASTIC && !DOPAMINE_GATED
                    h_bar = (i < N_DIM) ? ((my_lam * h_bar + my_om_lam * h) * my_nm) : 0.0f;
                    if (ablate_code != 1) {
                        float gh_dot = warp_sum32((i < N_DIM) ? (h * my_wgh) : 0.0f);
                        float mh_dot = warp_sum32((i < N_DIM) ? (h * my_wmh) : 0.0f);
                        float gate = dev_sigmoid(gh_dot + ((tt < 2) ? gx_e : 0.0f) + s_bgate);
                        float mod = tanhf(mh_dot + ((tt < 2) ? mx_e : 0.0f) + s_bmod);
                        float err = gate * (comp_c * s_eta * mod * (my_alpha * h + my_om_alpha * h_bar) - fast_cur);
                        if (i < N_DIM) {
                            #pragma unroll
                            for (int j = 0; j < N_DIM; ++j) frow[j] = fmaf(err, sKey[j], frow[j]);
                        }
                    }
#endif
                }
            }
        } // end step s loop

        // --- Terminal sequence scoring & single scalar reward at step H-1 ---
        if (i == 0) {
            int base_t0 = (lv * 2 + 0) * HORIZON;
            int base_t1 = (lv * 2 + 1) * HORIZON;
            int m_hits = 0;
            int tgt_sum = 0;
            for (int u = 0; u < HORIZON; ++u) {
                int tgt0 = targets[base_t0 + u];
                int tgt1 = targets[base_t1 + u];
                int tgt = (ctx == 0) ? tgt0 : tgt1;
                float is_hit = (sActs[u] == tgt) ? 1.0f : 0.0f;
                sStepHits[u] += is_hit;
                m_hits += (sActs[u] == tgt) ? 1 : 0;
                tgt_sum += tgt;
                if (visit >= 2 && tgt0 != tgt1) {
                    sOppCnt[u] += 1.0f;
                    sOppHits[u] += is_hit;
                }
            }
            float is_exact = (m_hits == HORIZON) ? 1.0f : 0.0f;
            float miss_frac = (float)(HORIZON - m_hits) / (float)HORIZON;
            float r_term = (m_hits == HORIZON) ? 1.0f : -(miss_frac * miss_frac);
            sRTerm = r_term;
            l_ret_sum += r_term;
            l_exact_sum += is_exact;
            if (visit >= 2 && tgt_sum > 0 && tgt_sum < HORIZON) {
                l_het_cnt += 1.0f;
                l_het_exact += is_exact;
            }
            if (visit >= sFlipV && ctx == sFlipCtx) {
                l_pf_cnt += 1.0f;
                l_pf_exact += is_exact;
            }
        }
        __syncwarp();

        float r_term = sRTerm;
        int a_last = sActs[HORIZON - 1];

        // --- Terminal feedback segment (6 ticks: 2 echo + 2 taste/dopamine + 2 settle) ---
        if (i < PORTS_DIM) {
            int raw_p = sPerm[i];
            sXVec[i] = (raw_p < P_EXT) ? sEcho[a_last][raw_p] : 0.0f;
        }
        __syncwarp();
        float ux_e = 0.0f;
        float taste0 = 0.5f * (r_term + 1.0f);
        float taste1 = 0.5f * (1.0f - r_term);
        float ux_t = (i < N_DIM) ? (taste0 * sU[i][sTasteSlot0] + taste1 * sU[i][sTasteSlot1]) : 0.0f;
        if (i < N_DIM) {
            #pragma unroll
            for (int q = 0; q < PORTS_DIM; ++q) ux_e = fmaf(sU[i][q], sXVec[q], ux_e);
        }
#if PLASTIC && !DOPAMINE_GATED
        float gx_e = warp_sum32((i < PORTS_DIM) ? (sWgx[i] * sXVec[i]) : 0.0f);
        float mx_e = warp_sum32((i < PORTS_DIM) ? (sWmx[i] * sXVec[i]) : 0.0f);
        float gx_t = taste0 * sWgx[sTasteSlot0] + taste1 * sWgx[sTasteSlot1];
        float mx_t = taste0 * sWmx[sTasteSlot0] + taste1 * sWmx[sTasteSlot1];
#endif
        for (int tf = 0; tf < 6; ++tf) {
            if (i < N_DIM) sH[i] = h;
            __syncwarp();
            float wh = 0.0f;
            if (i < N_DIM) {
                #pragma unroll
                for (int j = 0; j < N_DIM; ++j) wh = fmaf(wrow[j], sH[j], wh);
            }
            float fast_cur = 0.0f;
#if PLASTIC && DOPAMINE_GATED
            float a = KEY_IS_RELU ? fmaxf(h, 0.0f) : h;
            float fc0 = warp_sum32((i < N_DIM) ? (f_act0 * a) : 0.0f);
            float fc1 = warp_sum32((i < N_DIM) ? (f_act1 * a) : 0.0f);
            if (ablate_code != 1) {
                float nsq = warp_sum32((i < N_DIM) ? (a * a) : 0.0f);
                float inv = rsqrtf(nsq + EPS_VAL);
                if (i == 0) fast_cur = fc0 * inv;
                else if (i == 1) fast_cur = fc1 * inv;
            }
#elif PLASTIC && !DOPAMINE_GATED
            float a = KEY_IS_RELU ? fmaxf(h, 0.0f) : h;
            float nsq = warp_sum32((i < N_DIM) ? (a * a) : 0.0f);
            float inv = rsqrtf(nsq + EPS_VAL);
            if (i < N_DIM) sKey[i] = a * inv;
            __syncwarp();
            float comp_c = sqrtf(nsq + EXP_CLAMP_EPS) * inv;
            if (ablate_code != 1 && i < N_DIM) {
                #pragma unroll
                for (int j = 0; j < N_DIM; ++j) fast_cur = fmaf(frow[j], sKey[j], fast_cur);
            }
#endif
            bool is_dop = (tf == 2 || tf == 3);
            float ux = (tf < 2) ? ux_e : (is_dop ? ux_t : 0.0f);
            h = (i < N_DIM) ? ((my_om_tau * h + my_tau * tanhf(wh + fast_cur + ux + my_b)) * my_nm) : 0.0f;
#if PLASTIC && DOPAMINE_GATED
            h_bar = (i < N_DIM) ? ((my_lam * h_bar + my_om_lam * h) * my_nm) : 0.0f;
            if (ablate_code != 1) {
                e_tr0 *= my_gamma_c;
                e_tr1 *= my_gamma_c;
                if (i < N_DIM) {
                    #pragma unroll
                    for (int j = 0; j < N_DIM; ++j) sCk[i][j] *= my_gamma_c;
                }
                __syncwarp();
                if (is_dop) {
                    float gh_dot = warp_sum32((i < N_DIM) ? (h * my_wgh) : 0.0f);
                    float gate = fabsf(r_term) * dev_sigmoid(gh_dot + s_bgate);
                    float tr_ck = warp_sum32((i < N_DIM) ? sCk[i][i] : 0.0f);
                    float g_eff = gate / fmaxf(1.0f, tr_ck);
                    if (i < N_DIM) {
                        sF[0][i] = f_act0;
                        sF[1][i] = f_act1;
                    }
                    __syncwarp();
                    if (i < N_DIM) {
                        float fck0 = 0.0f, fck1 = 0.0f;
                        #pragma unroll
                        for (int j = 0; j < N_DIM; ++j) {
                            float cji = sCk[j][i];
                            fck0 = fmaf(sF[0][j], cji, fck0);
                            fck1 = fmaf(sF[1][j], cji, fck1);
                        }
                        f_act0 += g_eff * (s_eta * r_term * e_tr0 - fck0);
                        f_act1 += g_eff * (s_eta * r_term * e_tr1 - fck1);
                    }
                    float keep_g = 1.0f - gate;
                    e_tr0 *= keep_g;
                    e_tr1 *= keep_g;
                    if (i < N_DIM) {
                        #pragma unroll
                        for (int j = 0; j < N_DIM; ++j) sCk[i][j] *= keep_g;
                    }
                    __syncwarp();
                }
            }
#elif PLASTIC && !DOPAMINE_GATED
            h_bar = (i < N_DIM) ? ((my_lam * h_bar + my_om_lam * h) * my_nm) : 0.0f;
            if (ablate_code != 1) {
                float gx = (tf < 2) ? gx_e : (is_dop ? gx_t : 0.0f);
                float mx = (tf < 2) ? mx_e : (is_dop ? mx_t : 0.0f);
                float gh_dot = warp_sum32((i < N_DIM) ? (h * my_wgh) : 0.0f);
                float mh_dot = warp_sum32((i < N_DIM) ? (h * my_wmh) : 0.0f);
                float gate = dev_sigmoid(gh_dot + gx + s_bgate);
                float mod = tanhf(mh_dot + mx + s_bmod);
                float err = gate * (comp_c * s_eta * mod * (my_alpha * h + my_om_alpha * h_bar) - fast_cur);
                if (i < N_DIM) {
                    #pragma unroll
                    for (int j = 0; j < N_DIM; ++j) frow[j] = fmaf(err, sKey[j], frow[j]);
                }
            }
#endif
        }
    } // end visit loop

#if PLASTIC
    float f_sq = 0.0f;
    if (out_fnorm && ablate_code != 1 && i < N_DIM) {
#if DOPAMINE_GATED
        f_sq = f_act0 * f_act0 + f_act1 * f_act1;
#else
        for (int j = 0; j < N_DIM; ++j) f_sq = fmaf(frow[j], frow[j], f_sq);
#endif
    }
    float f_tot = warp_sum32(f_sq);
    if (i == 0 && out_fnorm && ablate_code != 1) {
        atomicAdd(&out_fnorm[k], sqrtf(fmaxf(f_tot, 0.0f)) / (float)L);
    }
#endif

    if (i < HORIZON) {
        atomicAdd(&out_step_hits[k * HORIZON + i], sStepHits[i] / (float)(L * V));
        atomicAdd(&out_opp_hits[k * HORIZON + i], sOppHits[i]);
        atomicAdd(&out_opp_cnt[k * HORIZON + i], sOppCnt[i]);
    }
    if (i == 0) {
        float inv_lv = 1.0f / (float)(L * V);
        atomicAdd(&out_return[k], l_ret_sum * inv_lv);
        atomicAdd(&out_exact_seq[k], l_exact_sum * inv_lv);
        atomicAdd(&out_pf_exact[k], l_pf_exact);
        atomicAdd(&out_pf_cnt[k], l_pf_cnt);
        atomicAdd(&out_het_exact[k], l_het_exact);
        atomicAdd(&out_het_cnt[k], l_het_cnt);
    }
}
"""
    return (header + body).encode("utf8")


def cuda_sequence_available(
    device: torch.device | str | None = None,
    width: int = 16,
    ports_dim: int = 16,
    action_dim: int = 2,
    horizon: int = 3,
) -> bool:
    if not torch.cuda.is_available() or not (2 <= int(width) <= 32):
        return False
    dev = torch.device("cuda" if device is None else device)
    if dev.type != "cuda":
        return False
    try:
        _get_nvrtc_backend().get_sequence_function(
            dev, int(width), int(ports_dim), int(action_dim), int(horizon), 1, 1, 1, 1
        )
        return True
    except Exception:
        return False


class FusedSequenceTraceRunner:
    """Register-resident NVRTC runner for V3 Pillar 3 H-step delayed-reward bounded matrix trace."""

    def __init__(
        self,
        width: int,
        k_pop: int,
        *,
        ports_dim: int = 16,
        action_dim: int = 2,
        horizon: int = 3,
        key_mode: str = "relu",
        plastic: bool = True,
        dopamine_gated: bool = True,
        multi_step_trace: bool = True,
        device: torch.device,
    ) -> None:
        self.width = int(width)
        self.ports_dim = int(ports_dim)
        self.action_dim = int(action_dim)
        self.horizon = int(horizon)
        self.k_pop = int(k_pop)
        self.key_is_relu = 1 if key_mode == "relu" else 0
        self.plastic = 1 if plastic else 0
        self.dopamine_gated = 1 if dopamine_gated else 0
        self.multi_step_trace = 1 if multi_step_trace else 0
        self.device = torch.device(device)
        self.backend = _get_nvrtc_backend()
        _, self.fn_seq = self.backend.get_sequence_function(
            self.device,
            self.width,
            self.ports_dim,
            self.action_dim,
            self.horizon,
            self.key_is_relu,
            self.plastic,
            self.dopamine_gated,
            self.multi_step_trace,
        )
        dev = self.device
        self.out_return = torch.zeros((self.k_pop,), device=dev, dtype=torch.float32)
        self.out_step_hits = torch.zeros((self.k_pop, self.horizon), device=dev, dtype=torch.float32)
        self.out_opp_hits = torch.zeros((self.k_pop, self.horizon), device=dev, dtype=torch.float32)
        self.out_opp_cnt = torch.zeros((self.k_pop, self.horizon), device=dev, dtype=torch.float32)
        self.out_exact_seq = torch.zeros((self.k_pop,), device=dev, dtype=torch.float32)
        self.out_pf_exact = torch.zeros((self.k_pop,), device=dev, dtype=torch.float32)
        self.out_pf_cnt = torch.zeros((self.k_pop,), device=dev, dtype=torch.float32)
        self.out_het_exact = torch.zeros((self.k_pop,), device=dev, dtype=torch.float32)
        self.out_het_cnt = torch.zeros((self.k_pop,), device=dev, dtype=torch.float32)
        self.out_fnorm = torch.zeros((self.k_pop,), device=dev, dtype=torch.float32)

    def zero_buffers(self, cur_k: int) -> None:
        self.out_return[:cur_k].zero_()
        self.out_step_hits[:cur_k].zero_()
        self.out_opp_hits[:cur_k].zero_()
        self.out_opp_cnt[:cur_k].zero_()
        self.out_exact_seq[:cur_k].zero_()
        self.out_pf_exact[:cur_k].zero_()
        self.out_pf_cnt[:cur_k].zero_()
        self.out_het_exact[:cur_k].zero_()
        self.out_het_cnt[:cur_k].zero_()
        self.out_fnorm[:cur_k].zero_()

    @torch.no_grad()
    def run(
        self,
        cached: tuple[torch.Tensor, ...],
        *,
        step_ctx_cue: torch.Tensor,
        echo: torch.Tensor,
        ctx_seq: torch.Tensor,
        targets: torch.Tensor,
        flip_v: torch.Tensor,
        flip_ctx: torch.Tensor,
        draws: torch.Tensor,
        port_perm: torch.Tensor | None = None,
        action_perm: torch.Tensor | None = None,
        deterministic: bool = False,
        ablate: str | None = None,
        collect_fnorm: bool = True,
        zero_outputs: bool = True,
    ) -> dict[str, torch.Tensor]:
        if ablate not in (None, "zero_F", "zero_h_ep"):
            raise ValueError(f"Unsupported ablation {ablate!r}")
        dev = self.device
        params = _unpack_cached(cached)
        cur_k = int(params[0].shape[0])
        if cur_k > int(self.out_return.numel()):
            self.k_pop = cur_k
            self.out_return = torch.zeros((cur_k,), device=dev, dtype=torch.float32)
            self.out_step_hits = torch.zeros((cur_k, self.horizon), device=dev, dtype=torch.float32)
            self.out_opp_hits = torch.zeros((cur_k, self.horizon), device=dev, dtype=torch.float32)
            self.out_opp_cnt = torch.zeros((cur_k, self.horizon), device=dev, dtype=torch.float32)
            self.out_exact_seq = torch.zeros((cur_k,), device=dev, dtype=torch.float32)
            self.out_pf_exact = torch.zeros((cur_k,), device=dev, dtype=torch.float32)
            self.out_pf_cnt = torch.zeros((cur_k,), device=dev, dtype=torch.float32)
            self.out_het_exact = torch.zeros((cur_k,), device=dev, dtype=torch.float32)
            self.out_het_cnt = torch.zeros((cur_k,), device=dev, dtype=torch.float32)
            self.out_fnorm = torch.zeros((cur_k,), device=dev, dtype=torch.float32)
        if zero_outputs:
            self.zero_buffers(cur_k)

        perm_p = port_perm.to(device=dev, dtype=torch.int32).contiguous() if port_perm is not None else None
        perm_a = action_perm.to(device=dev, dtype=torch.int32).contiguous() if action_perm is not None else None
        sc_c = step_ctx_cue.to(device=dev, dtype=torch.float32).contiguous()
        ec_c = echo.to(device=dev, dtype=torch.float32).contiguous()
        cs_i32 = ctx_seq.to(device=dev, dtype=torch.int32).contiguous()
        tg_i32 = targets.to(device=dev, dtype=torch.int32).contiguous()
        fv_i32 = flip_v.to(device=dev, dtype=torch.int32).contiguous()
        fc_i32 = flip_ctx.to(device=dev, dtype=torch.int32).contiguous()
        dr_f = draws.to(device=dev, dtype=torch.float32).contiguous()

        lives, visits = int(cs_i32.shape[0]), int(cs_i32.shape[1])
        ablate_code = 0 if ablate is None else (1 if ablate == "zero_F" else 2)

        c_args = [
            *[ctypes.c_uint64(t.data_ptr()) for t in params],
            ctypes.c_uint64(perm_p.data_ptr() if perm_p is not None else 0),
            ctypes.c_uint64(perm_a.data_ptr() if perm_a is not None else 0),
            ctypes.c_uint64(sc_c.data_ptr()),
            ctypes.c_uint64(ec_c.data_ptr()),
            ctypes.c_uint64(cs_i32.data_ptr()),
            ctypes.c_uint64(tg_i32.data_ptr()),
            ctypes.c_uint64(fv_i32.data_ptr()),
            ctypes.c_uint64(fc_i32.data_ptr()),
            ctypes.c_uint64(dr_f.data_ptr()),
            ctypes.c_uint64(self.out_return.data_ptr()),
            ctypes.c_uint64(self.out_step_hits.data_ptr()),
            ctypes.c_uint64(self.out_opp_hits.data_ptr()),
            ctypes.c_uint64(self.out_opp_cnt.data_ptr()),
            ctypes.c_uint64(self.out_exact_seq.data_ptr()),
            ctypes.c_uint64(self.out_pf_exact.data_ptr()),
            ctypes.c_uint64(self.out_pf_cnt.data_ptr()),
            ctypes.c_uint64(self.out_het_exact.data_ptr()),
            ctypes.c_uint64(self.out_het_cnt.data_ptr()),
            ctypes.c_uint64(self.out_fnorm.data_ptr() if collect_fnorm else 0),
            ctypes.c_int(lives),
            ctypes.c_int(visits),
            ctypes.c_int(1 if deterministic else 0),
            ctypes.c_int(ablate_code),
        ]
        _launch(self.backend, self.fn_seq, (lives, cur_k, 1), (32, 1, 1), c_args, dev)

        step_acc = self.out_step_hits[:cur_k]
        opp_steps = self.out_opp_hits[:cur_k] / self.out_opp_cnt[:cur_k].clamp_min(1.0)
        out = {
            "mean_return": self.out_return[:cur_k],
            "step_acc_mean": step_acc.mean(dim=-1),
            **{f"step{s}_acc": step_acc[:, s] for s in range(self.horizon)},
            **{f"step{s}_opp": opp_steps[:, s] for s in range(self.horizon)},
            "opp_mean": opp_steps.mean(dim=-1),
            "seq_exact_acc": self.out_exact_seq[:cur_k],
            "post_flip_exact_acc": self.out_pf_exact[:cur_k] / self.out_pf_cnt[:cur_k].clamp_min(1.0),
            "het_exact_acc": self.out_het_exact[:cur_k] / self.out_het_cnt[:cur_k].clamp_min(1.0),
        }
        if collect_fnorm:
            out["mean_F_norm"] = self.out_fnorm[:cur_k]
        return out


class FusedSequenceNESRunner:
    """Zero-sync GPU Rank-NES engine pairing `scatter` + `FusedSequenceTraceRunner` + `rank_adam_step`."""

    def __init__(
        self,
        width: int,
        k_pop: int,
        *,
        ports_dim: int = 16,
        action_dim: int = 2,
        horizon: int = 3,
        key_mode: str = "relu",
        plastic: bool = True,
        dopamine_gated: bool = True,
        multi_step_trace: bool = True,
        seed: int = 0,
        device: torch.device,
    ) -> None:
        if k_pop > 1024 or k_pop % 2 != 0:
            raise ValueError(f"FusedSequenceNESRunner requires even k_pop <= 1024, got {k_pop}")
        self.width = int(width)
        self.ports_dim = int(ports_dim)
        self.action_dim = int(action_dim)
        self.horizon = int(horizon)
        self.k_pop = int(k_pop)
        self.plastic = 1 if plastic else 0
        self.dopamine_gated = 1 if dopamine_gated else 0
        self.multi_step_trace = 1 if multi_step_trace else 0
        self.seed = int(seed) & 0xFFFFFFFF
        self.device = torch.device(device)
        self.backend = _get_nvrtc_backend()
        _, self.fn_scatter, self.fn_step = self.backend.get_nes_functions(
            self.device, self.width, self.plastic, self.dopamine_gated, ports_dim=self.ports_dim
        )
        self.rollout = FusedSequenceTraceRunner(
            self.width,
            self.k_pop,
            ports_dim=self.ports_dim,
            action_dim=self.action_dim,
            horizon=self.horizon,
            key_mode=key_mode,
            plastic=plastic,
            dopamine_gated=dopamine_gated,
            multi_step_trace=multi_step_trace,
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


def _online_single_life_kernel_source(
    h_dim: int = 30,
    ports_dim: int = 16,
    action_dim: int = 2,
) -> bytes:
    """Generate zero-spill NVRTC kernels for single-life (`K = 1`) online block training & batch eval."""
    if not 2 <= int(h_dim) <= 31:
        raise ValueError(f"h_dim must satisfy 2 <= h_dim <= 31, got {h_dim}")
    if not 4 <= int(ports_dim) <= 32:
        raise ValueError(f"ports_dim must satisfy 4 <= ports_dim <= 32, got {ports_dim}")
    if int(action_dim) != 2:
        raise ValueError(f"online kernel specializes action_dim == 2, got {action_dim}")
    p_ext = int(ports_dim) - 2
    header = f"""
#define H_DIM {int(h_dim)}
#define PORTS_DIM {int(ports_dim)}
#define P_EXT {p_ext}
#define ACTION_DIM {int(action_dim)}
#define EPS_VAL 1e-4f
#define LOGIT_CAP_VAL 6.0f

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

    body = r"""
extern "C" __global__ void fused_online_block_train(
    const float* __restrict__ w_hh,          // (H_DIM, H_DIM)
    const float* __restrict__ u_h,           // (H_DIM, PORTS_DIM)
    const float* __restrict__ b_h,           // (H_DIM,)
    const float* __restrict__ w_ah,          // (ACTION_DIM, H_DIM)
    const float* __restrict__ b_a,           // (ACTION_DIM,)
    const float* __restrict__ tau_h,         // (H_DIM,)
    float*       __restrict__ state_h,       // (H_DIM,)
    float*       __restrict__ state_h_ema,   // (H_DIM,)
    float*       __restrict__ state_f,       // (ACTION_DIM, H_DIM)
    float*       __restrict__ state_scalars, // (4,) [r_base, slow_r_base, r_ema, slow_r_ema]
    const float* __restrict__ x1_ext,        // (V, P_EXT)
    const float* __restrict__ x2_ext,        // (V, P_EXT)
    const int*   __restrict__ tgt,           // (V,)
    const float* __restrict__ draws,         // (V,)
    const float* __restrict__ shuf_r,        // (V,) or nullptr
    const float* __restrict__ xi1,           // (V, H_DIM) or nullptr
    const float* __restrict__ xi2,           // (V, H_DIM) or nullptr
    const int*   __restrict__ port_perm,     // (PORTS_DIM,) or nullptr
    const int*   __restrict__ action_perm,   // (ACTION_DIM,) or nullptr
    float*       __restrict__ out_g_wh,      // (H_DIM, H_DIM)
    float*       __restrict__ out_g_uh,      // (H_DIM, PORTS_DIM)
    float*       __restrict__ out_g_bh,      // (H_DIM,)
    float*       __restrict__ out_g_wa,      // (ACTION_DIM, H_DIM)
    float*       __restrict__ out_g_ba,      // (ACTION_DIM,)
    float*       __restrict__ out_cov_x,     // (PORTS_DIM, PORTS_DIM)
    float*       __restrict__ out_cov_h,     // (H_DIM + 1, H_DIM + 1)
    float*       __restrict__ out_stats,     // (3,) [ep_r_sum, ep_slow_r_sum, ep_hits]
    int V, float sigma_eff, float eta_f, float gain, int use_slow, int use_fast
) {
    int i = (int)threadIdx.x; // 0..31

    __shared__ float sW_hh[H_DIM][H_DIM];
    __shared__ float sU_h[H_DIM][PORTS_DIM];
    __shared__ float sGWh[H_DIM][H_DIM];
    __shared__ float sGUh[H_DIM][PORTS_DIM];
    __shared__ float sCovX[PORTS_DIM][PORTS_DIM];
    __shared__ float sCovH[H_DIM + 1][H_DIM + 1];
    __shared__ float sW_ah[ACTION_DIM][H_DIM];
    __shared__ float sF[ACTION_DIM][H_DIM];
    __shared__ float sGWa[ACTION_DIM][H_DIM];
    __shared__ float sH[H_DIM];
    __shared__ float sHNew[H_DIM];
    __shared__ float sHEma[H_DIM];
    __shared__ float sTau[H_DIM];
    __shared__ float sBh[H_DIM];
    __shared__ float sGbh[H_DIM];
    __shared__ float sHSum1[H_DIM];
    __shared__ float sHSum2[H_DIM];
    __shared__ float sX1[PORTS_DIM];
    __shared__ float sX2[PORTS_DIM];
    __shared__ float sBa[ACTION_DIM];
    __shared__ float sGba[ACTION_DIM];
    __shared__ int   sPerm[PORTS_DIM];
    __shared__ int   sActPerm[ACTION_DIM];
    __shared__ int   sInvAct[ACTION_DIM];
    __shared__ float sRBase, sSlowRBase, sREma, sSlowREma;
    __shared__ float sEpRSum, sEpSlowRSum, sEpHits, sAdvC, sMV0, sMV1, sR;
    __shared__ int   sPhysAct;

    for (int idx = i; idx < H_DIM * H_DIM; idx += 32) {
        int r = idx / H_DIM, c = idx % H_DIM;
        sW_hh[r][c] = w_hh[idx];
        sGWh[r][c] = 0.0f;
    }
    for (int idx = i; idx < H_DIM * PORTS_DIM; idx += 32) {
        int r = idx / PORTS_DIM, c = idx % PORTS_DIM;
        sU_h[r][c] = u_h[idx];
        sGUh[r][c] = 0.0f;
    }
    for (int idx = i; idx < PORTS_DIM * PORTS_DIM; idx += 32) {
        sCovX[idx / PORTS_DIM][idx % PORTS_DIM] = 0.0f;
    }
    for (int idx = i; idx < (H_DIM + 1) * (H_DIM + 1); idx += 32) {
        sCovH[idx / (H_DIM + 1)][idx % (H_DIM + 1)] = 0.0f;
    }
    if (i < H_DIM) {
        sH[i] = state_h[i];
        sHEma[i] = state_h_ema[i];
        sTau[i] = tau_h[i];
        sBh[i] = b_h[i];
        sGbh[i] = 0.0f;
        for (int a = 0; a < ACTION_DIM; ++a) {
            sW_ah[a][i] = w_ah[a * H_DIM + i];
            sF[a][i] = use_fast ? state_f[a * H_DIM + i] : 0.0f;
            sGWa[a][i] = 0.0f;
        }
    }
    if (i < PORTS_DIM) {
        sPerm[i] = port_perm ? port_perm[i] : i;
    }
    if (i < ACTION_DIM) {
        sBa[i] = b_a[i];
        sGba[i] = 0.0f;
        sActPerm[i] = action_perm ? action_perm[i] : i;
    }
    if (i == 0) {
        sRBase = state_scalars[0];
        sSlowRBase = state_scalars[1];
        sREma = state_scalars[2];
        sSlowREma = state_scalars[3];
        sEpRSum = 0.0f;
        sEpSlowRSum = 0.0f;
        sEpHits = 0.0f;
    }
    __syncwarp();

    if (i == 0) {
        for (int a = 0; a < ACTION_DIM; ++a) sInvAct[sActPerm[a]] = a;
    }
    __syncwarp();

    for (int v = 0; v < V; ++v) {
        if (i < PORTS_DIM) {
            int rp = sPerm[i];
            sX1[i] = (rp < P_EXT) ? x1_ext[v * P_EXT + rp] : 0.0f;
            sX2[i] = (rp < P_EXT) ? x2_ext[v * P_EXT + rp] : 0.0f;
        }
        if (i < H_DIM) {
            sHSum1[i] = 0.0f;
            sHSum2[i] = 0.0f;
        }
        __syncwarp();

        if (i < PORTS_DIM) {
            float x1i = sX1[i], x2i = sX2[i];
            for (int q = 0; q < PORTS_DIM; ++q) {
                sCovX[i][q] += 2.0f * (x1i * sX1[q] + x2i * sX2[q]);
            }
        }

        float my_xi1 = (i < H_DIM && use_slow && sigma_eff > 1e-4f && xi1) ? xi1[v * H_DIM + i] : 0.0f;
        float my_xi2 = (i < H_DIM && use_slow && sigma_eff > 1e-4f && xi2) ? xi2[v * H_DIM + i] : 0.0f;

        for (int tk = 0; tk < 5; ++tk) {
            float hp = (i < H_DIM) ? sH[i] : 0.0f;
            float hp_aug = (i < H_DIM) ? hp : ((i == H_DIM) ? 1.0f : 0.0f);
            if (i <= H_DIM) {
                for (int j = 0; j < H_DIM; ++j) sCovH[i][j] += hp_aug * sH[j];
                sCovH[i][H_DIM] += hp_aug;
            }
            if (i < H_DIM) {
                if (tk < 3) sHSum1[i] += hp;
                else sHSum2[i] += hp;

                float acc = sBh[i] + ((tk < 3) ? my_xi1 : my_xi2);
                for (int j = 0; j < H_DIM; ++j) acc = fmaf(sW_hh[i][j], sH[j], acc);
                if (tk < 2) {
                    for (int q = 0; q < PORTS_DIM; ++q) acc = fmaf(sU_h[i][q], sX1[q], acc);
                } else if (tk >= 3) {
                    for (int q = 0; q < PORTS_DIM; ++q) acc = fmaf(sU_h[i][q], sX2[q], acc);
                }
                float mt = sTau[i];
                sHNew[i] = (1.0f - mt) * hp + mt * tanhf(acc);
            }
            __syncwarp();
            if (i < H_DIM) sH[i] = sHNew[i];
            __syncwarp();
        }

        float hdec_aug = (i < H_DIM) ? sH[i] : ((i == H_DIM) ? 1.0f : 0.0f);
        if (i <= H_DIM) {
            for (int j = 0; j < H_DIM; ++j) sCovH[i][j] += hdec_aug * sH[j];
            sCovH[i][H_DIM] += hdec_aug;
        }
        if (i < H_DIM) sHEma[i] = 0.85f * sHEma[i] + 0.15f * sH[i];
        __syncwarp();

        float hi = (i < H_DIM) ? sH[i] : 0.0f;
        float dv = (i < H_DIM) ? (hi - sHEma[i]) : 0.0f;
        float dv_mean = warp_sum32(dv) / (float)H_DIM;
        float ak = (i < H_DIM) ? fmaxf(dv - dv_mean, 0.0f) : 0.0f;
        float nsq = warp_sum32(ak * ak);
        float k_i = (i < H_DIM) ? (ak * rsqrtf(nsq + EPS_VAL)) : 0.0f;

        float sp0 = warp_sum32((i < H_DIM) ? (sW_ah[0][i] * hi) : 0.0f) + sBa[0];
        float sp1 = warp_sum32((i < H_DIM) ? (sW_ah[1][i] * hi) : 0.0f) + sBa[1];
        float fk0 = use_fast ? warp_sum32((i < H_DIM) ? (sF[0][i] * k_i) : 0.0f) : 0.0f;
        float fk1 = use_fast ? warp_sum32((i < H_DIM) ? (sF[1][i] * k_i) : 0.0f) : 0.0f;

        if (i == 0) {
            int pa0 = sInvAct[0], pa1 = sInvAct[1];
            float slow_log0 = (pa0 == 0) ? sp0 : sp1;
            float slow_log1 = (pa1 == 0) ? sp0 : sp1;
            float fast_log0 = (pa0 == 0) ? fk0 : fk1;
            float fast_log1 = (pa1 == 0) ? fk0 : fk1;
            float ap0 = slow_log0 + fast_log0;
            float ap1 = slow_log1 + fast_log1;
            float lg0 = LOGIT_CAP_VAL * tanhf((gain * ap0) / LOGIT_CAP_VAL);
            float lg1 = LOGIT_CAP_VAL * tanhf((gain * ap1) / LOGIT_CAP_VAL);
            float p1 = dev_sigmoid(lg1 - lg0);
            int act = (draws[v] < p1) ? 1 : 0;
            int phys_act = sInvAct[act];
            int slow_act = (slow_log1 > slow_log0) ? 1 : 0;
            float hit = (act == tgt[v]) ? 1.0f : 0.0f;
            float r = shuf_r ? shuf_r[v] : (2.0f * hit - 1.0f);
            float r_slow = (slow_act == act) ? r : -r;

            sEpHits += hit;
            sEpRSum += r;
            sEpSlowRSum += r_slow;
            float adv_tot = r - sRBase;
            float adv_slow = r_slow - sSlowRBase;
            sRBase = 0.94f * sRBase + 0.06f * r;
            sSlowRBase = 0.94f * sSlowRBase + 0.06f * r_slow;
            sREma = 0.98f * sREma + 0.02f * r;
            sSlowREma = 0.985f * sSlowREma + 0.015f * r_slow;

            sAdvC = 0.5f * adv_tot + 0.5f * adv_slow;
            sR = r;
            sPhysAct = phys_act;

            if (use_slow) {
                float slow_diff = fminf(fmaxf(gain * (slow_log1 - slow_log0), -8.0f), 8.0f);
                float slow_p1 = dev_sigmoid(slow_diff);
                float spc = (act == 1) ? slow_p1 : (1.0f - slow_p1);
                float m_step = (r > 0.0f) ? (1.0f - spc) : (-spc);
                sMV0 = 2.0f * m_step * ((phys_act == 0) ? 1.0f : -1.0f);
                sMV1 = 2.0f * m_step * ((phys_act == 1) ? 1.0f : -1.0f);
            } else {
                sMV0 = 0.0f;
                sMV1 = 0.0f;
            }
        }
        __syncwarp();

        float f2s0 = 0.0f, f2s1 = 0.0f;
        if (use_fast) {
            float eff_p0 = (sPhysAct == 0) ? 1.0f : -1.0f;
            float eff_p1 = (sPhysAct == 1) ? 1.0f : -1.0f;
            float f_up0 = 0.0f, f_up1 = 0.0f;
            if (i < H_DIM) {
                f_up0 = 0.96f * sF[0][i] + 0.85f * (eta_f * sR * eff_p0 - fk0) * k_i;
                f_up1 = 0.96f * sF[1][i] + 0.85f * (eta_f * sR * eff_p1 - fk1) * k_i;
                sF[0][i] = f_up0;
                sF[1][i] = f_up1;
            }
            float fk_now0 = warp_sum32((i < H_DIM) ? (f_up0 * k_i) : 0.0f);
            float fk_now1 = warp_sum32((i < H_DIM) ? (f_up1 * k_i) : 0.0f);
            if (use_slow && sR > 0.0f && sREma > 0.25f) {
                float sig0 = (fk_now0 > 0.0f) ? 1.0f : ((fk_now0 < 0.0f) ? -1.0f : 0.0f);
                float sig1 = (fk_now1 > 0.0f) ? 1.0f : ((fk_now1 < 0.0f) ? -1.0f : 0.0f);
                float mr0 = fminf(fmaxf(2.2f - sig0 * sp0, 0.0f), 2.5f) / 2.5f;
                float mr1 = fminf(fmaxf(2.2f - sig1 * sp1, 0.0f), 2.5f) / 2.5f;
                f2s0 = 0.8f * fminf(fmaxf(fk_now0, -2.0f), 2.0f) * mr0;
                f2s1 = 0.8f * fminf(fmaxf(fk_now1, -2.0f), 2.0f) * mr1;
            }
        }

        if (use_slow) {
            float mv0 = sMV0 + f2s0;
            float mv1 = sMV1 + f2s1;
            if (i < H_DIM) {
                sGWa[0][i] += mv0 * hi;
                sGWa[1][i] += mv1 * hi;
            }
            if (i == 0) {
                sGba[0] += mv0;
                sGba[1] += mv1;
            }
            if (sigma_eff > 1e-4f && i < H_DIM) {
                float sc = sAdvC / (2.5f * sigma_eff * sigma_eff);
                for (int j = 0; j < H_DIM; ++j) {
                    sGWh[i][j] += sc * (my_xi1 * sHSum1[j] + my_xi2 * sHSum2[j]);
                }
                for (int q = 0; q < PORTS_DIM; ++q) {
                    sGUh[i][q] += sc * (my_xi1 * (2.0f * sX1[q]) + my_xi2 * (2.0f * sX2[q]));
                }
                sGbh[i] += sc * (3.0f * my_xi1 + 2.0f * my_xi2);
            }
        }

        if (i < H_DIM) sH[i] *= 0.05f;
        __syncwarp();
    } // end visit loop

    if (use_fast && i < H_DIM) {
        sF[0][i] *= 0.85f;
        sF[1][i] *= 0.85f;
    }
    __syncwarp();

    float inv_v = 1.0f / (float)V;
    if (i < H_DIM) {
        state_h[i] = sH[i];
        state_h_ema[i] = sHEma[i];
        if (use_fast) {
            state_f[0 * H_DIM + i] = sF[0][i];
            state_f[1 * H_DIM + i] = sF[1][i];
        }
        out_g_bh[i] = sGbh[i] * inv_v;
        out_g_wa[0 * H_DIM + i] = sGWa[0][i] * inv_v;
        out_g_wa[1 * H_DIM + i] = sGWa[1][i] * inv_v;
    }
    for (int idx = i; idx < H_DIM * H_DIM; idx += 32) {
        out_g_wh[idx] = sGWh[idx / H_DIM][idx % H_DIM] * inv_v;
    }
    for (int idx = i; idx < H_DIM * PORTS_DIM; idx += 32) {
        out_g_uh[idx] = sGUh[idx / PORTS_DIM][idx % PORTS_DIM] * inv_v;
    }
    for (int idx = i; idx < PORTS_DIM * PORTS_DIM; idx += 32) {
        out_cov_x[idx] = sCovX[idx / PORTS_DIM][idx % PORTS_DIM];
    }
    for (int idx = i; idx < (H_DIM + 1) * (H_DIM + 1); idx += 32) {
        out_cov_h[idx] = sCovH[idx / (H_DIM + 1)][idx % (H_DIM + 1)];
    }
    if (i < ACTION_DIM) out_g_ba[i] = sGba[i] * inv_v;
    if (i == 0) {
        state_scalars[0] = sRBase;
        state_scalars[1] = sSlowRBase;
        state_scalars[2] = sREma;
        state_scalars[3] = sSlowREma;
        out_stats[0] = sEpRSum;
        out_stats[1] = sEpSlowRSum;
        out_stats[2] = sEpHits;
    }
}

extern "C" __global__ void fused_online_eval_batch(
    const float* __restrict__ w_hh,         // (K, H_DIM, H_DIM)
    const float* __restrict__ u_h,          // (K, H_DIM, PORTS_DIM)
    const float* __restrict__ b_h,          // (K, H_DIM)
    const float* __restrict__ w_ah,         // (K, ACTION_DIM, H_DIM)
    const float* __restrict__ b_a,          // (K, ACTION_DIM)
    const float* __restrict__ tau_h,        // (K, H_DIM)
    const int*   __restrict__ port_perm,    // (PORTS_DIM,) or nullptr
    const int*   __restrict__ action_perm,  // (ACTION_DIM,) or nullptr
    const float* __restrict__ x1_ext,       // (L, V, P_EXT)
    const float* __restrict__ x2_ext,       // (L, V, P_EXT)
    const int*   __restrict__ tgt,          // (L, V)
    const int*   __restrict__ is_opp,       // (L, V)
    const float* __restrict__ draws,        // (L, V)
    float*       __restrict__ out_acc,      // (K,) zero-init
    float*       __restrict__ out_opp_hits, // (K,) zero-init
    float*       __restrict__ out_opp_cnt,  // (K,) zero-init
    float*       __restrict__ out_slow_r,   // (K,) zero-init
    float*       __restrict__ out_fnorm,    // (K,) zero-init
    float*       __restrict__ out_cov_x,    // (PORTS_DIM, PORTS_DIM) or nullptr
    float*       __restrict__ out_cov_h,    // (H_DIM + 1, H_DIM + 1) or nullptr
    int L, int V, float eta_f, float gain, int use_fast, int ablate_code, int collect_cov
) {
    int l = (int)blockIdx.x;
    int k = (int)blockIdx.y;
    if (l >= L) return;
    int i = (int)threadIdx.x;

    __shared__ float sW_hh[H_DIM][H_DIM];
    __shared__ float sU_h[H_DIM][PORTS_DIM];
    __shared__ float sW_ah[ACTION_DIM][H_DIM];
    __shared__ float sF[ACTION_DIM][H_DIM];
    __shared__ float sH[H_DIM];
    __shared__ float sHNew[H_DIM];
    __shared__ float sHEma[H_DIM];
    __shared__ float sTau[H_DIM];
    __shared__ float sBh[H_DIM];
    __shared__ float sBa[ACTION_DIM];
    __shared__ float sX1[PORTS_DIM];
    __shared__ float sX2[PORTS_DIM];
    __shared__ int   sPerm[PORTS_DIM];
    __shared__ int   sActPerm[ACTION_DIM];
    __shared__ int   sInvAct[ACTION_DIM];
    __shared__ float sCovX[PORTS_DIM][PORTS_DIM];
    __shared__ float sCovH[H_DIM + 1][H_DIM + 1];
    __shared__ float sR;
    __shared__ int   sPhysAct;

    int fast_active = (use_fast != 0 && ablate_code != 1) ? 1 : 0;
    bool record_cov = (collect_cov != 0 && k == 0);

    for (int idx = i; idx < H_DIM * H_DIM; idx += 32) {
        sW_hh[idx / H_DIM][idx % H_DIM] = w_hh[k * H_DIM * H_DIM + idx];
    }
    for (int idx = i; idx < H_DIM * PORTS_DIM; idx += 32) {
        sU_h[idx / PORTS_DIM][idx % PORTS_DIM] = u_h[k * H_DIM * PORTS_DIM + idx];
    }
    if (i < H_DIM) {
        sH[i] = 0.0f;
        sHEma[i] = 0.0f;
        sTau[i] = tau_h[k * H_DIM + i];
        sBh[i] = b_h[k * H_DIM + i];
        for (int a = 0; a < ACTION_DIM; ++a) {
            sW_ah[a][i] = w_ah[(k * ACTION_DIM + a) * H_DIM + i];
            sF[a][i] = 0.0f;
        }
    }
    if (i < PORTS_DIM) sPerm[i] = port_perm ? port_perm[i] : i;
    if (i < ACTION_DIM) {
        sBa[i] = b_a[k * ACTION_DIM + i];
        sActPerm[i] = action_perm ? action_perm[i] : i;
    }
    if (record_cov) {
        for (int idx = i; idx < PORTS_DIM * PORTS_DIM; idx += 32) {
            sCovX[idx / PORTS_DIM][idx % PORTS_DIM] = 0.0f;
        }
        for (int idx = i; idx < (H_DIM + 1) * (H_DIM + 1); idx += 32) {
            sCovH[idx / (H_DIM + 1)][idx % (H_DIM + 1)] = 0.0f;
        }
    }
    __syncwarp();
    if (i == 0) {
        for (int a = 0; a < ACTION_DIM; ++a) sInvAct[sActPerm[a]] = a;
    }
    __syncwarp();

    float l_acc = 0.0f, l_opp_hits = 0.0f, l_opp_cnt = 0.0f, l_slow_r = 0.0f;

    for (int v = 0; v < V; ++v) {
        int lv = l * V + v;
        if (i < PORTS_DIM) {
            int rp = sPerm[i];
            sX1[i] = (rp < P_EXT) ? x1_ext[lv * P_EXT + rp] : 0.0f;
            sX2[i] = (rp < P_EXT) ? x2_ext[lv * P_EXT + rp] : 0.0f;
        }
        __syncwarp();

        if (record_cov && i < PORTS_DIM) {
            float x1i = sX1[i], x2i = sX2[i];
            for (int q = 0; q < PORTS_DIM; ++q) {
                sCovX[i][q] += 2.0f * (x1i * sX1[q] + x2i * sX2[q]);
            }
        }

        for (int tk = 0; tk < 5; ++tk) {
            if (ablate_code == 2 && tk == 3) {
                if (i < H_DIM) sH[i] = 0.0f;
                __syncwarp();
            }
            if (record_cov && i <= H_DIM) {
                float h_aug = (i < H_DIM) ? sH[i] : 1.0f;
                for (int j = 0; j < H_DIM; ++j) sCovH[i][j] += h_aug * sH[j];
                sCovH[i][H_DIM] += h_aug;
            }
            if (i < H_DIM) {
                float hp = sH[i];
                float acc = sBh[i];
                for (int j = 0; j < H_DIM; ++j) acc = fmaf(sW_hh[i][j], sH[j], acc);
                if (tk < 2) {
                    for (int q = 0; q < PORTS_DIM; ++q) acc = fmaf(sU_h[i][q], sX1[q], acc);
                } else if (tk >= 3) {
                    for (int q = 0; q < PORTS_DIM; ++q) acc = fmaf(sU_h[i][q], sX2[q], acc);
                }
                float mt = sTau[i];
                sHNew[i] = (1.0f - mt) * hp + mt * tanhf(acc);
            }
            __syncwarp();
            if (i < H_DIM) sH[i] = sHNew[i];
            __syncwarp();
        }

        if (record_cov && i <= H_DIM) {
            float hdec_aug = (i < H_DIM) ? sH[i] : 1.0f;
            for (int j = 0; j < H_DIM; ++j) sCovH[i][j] += hdec_aug * sH[j];
            sCovH[i][H_DIM] += hdec_aug;
        }
        if (i < H_DIM) sHEma[i] = 0.85f * sHEma[i] + 0.15f * sH[i];
        __syncwarp();

        float hi = (i < H_DIM) ? sH[i] : 0.0f;
        float dv = (i < H_DIM) ? (hi - sHEma[i]) : 0.0f;
        float dv_mean = warp_sum32(dv) / (float)H_DIM;
        float ak = (i < H_DIM) ? fmaxf(dv - dv_mean, 0.0f) : 0.0f;
        float nsq = warp_sum32(ak * ak);
        float k_i = (i < H_DIM) ? (ak * rsqrtf(nsq + EPS_VAL)) : 0.0f;

        float sp0 = warp_sum32((i < H_DIM) ? (sW_ah[0][i] * hi) : 0.0f) + sBa[0];
        float sp1 = warp_sum32((i < H_DIM) ? (sW_ah[1][i] * hi) : 0.0f) + sBa[1];
        float fk0 = fast_active ? warp_sum32((i < H_DIM) ? (sF[0][i] * k_i) : 0.0f) : 0.0f;
        float fk1 = fast_active ? warp_sum32((i < H_DIM) ? (sF[1][i] * k_i) : 0.0f) : 0.0f;

        if (i == 0) {
            int pa0 = sInvAct[0], pa1 = sInvAct[1];
            float slow_log0 = (pa0 == 0) ? sp0 : sp1;
            float slow_log1 = (pa1 == 0) ? sp0 : sp1;
            float fast_log0 = (pa0 == 0) ? fk0 : fk1;
            float fast_log1 = (pa1 == 0) ? fk0 : fk1;
            float lg0 = LOGIT_CAP_VAL * tanhf((gain * (slow_log0 + fast_log0)) / LOGIT_CAP_VAL);
            float lg1 = LOGIT_CAP_VAL * tanhf((gain * (slow_log1 + fast_log1)) / LOGIT_CAP_VAL);
            float p1 = dev_sigmoid(lg1 - lg0);
            int act = (draws[lv] < p1) ? 1 : 0;
            int slow_act = (slow_log1 > slow_log0) ? 1 : 0;
            float hit = (act == tgt[lv]) ? 1.0f : 0.0f;
            float r = 2.0f * hit - 1.0f;
            float r_slow = (slow_act == act) ? r : -r;

            l_acc += hit;
            l_slow_r += r_slow;
            if (is_opp[lv] != 0) {
                l_opp_cnt += 1.0f;
                l_opp_hits += hit;
            }
            sR = r;
            sPhysAct = sInvAct[act];
        }
        __syncwarp();

        if (fast_active && i < H_DIM) {
            float eff_p0 = (sPhysAct == 0) ? 1.0f : -1.0f;
            float eff_p1 = (sPhysAct == 1) ? 1.0f : -1.0f;
            sF[0][i] = 0.96f * sF[0][i] + 0.85f * (eta_f * sR * eff_p0 - fk0) * k_i;
            sF[1][i] = 0.96f * sF[1][i] + 0.85f * (eta_f * sR * eff_p1 - fk1) * k_i;
        }
        if (i < H_DIM) sH[i] *= 0.05f;
        __syncwarp();
    } // end visit loop

    float f_sq = 0.0f;
    if (fast_active && i < H_DIM) f_sq = sF[0][i] * sF[0][i] + sF[1][i] * sF[1][i];
    float f_tot = warp_sum32(f_sq);
    if (i == 0) {
        float inv_lv = 1.0f / (float)(L * V);
        atomicAdd(&out_acc[k], l_acc * inv_lv);
        atomicAdd(&out_opp_hits[k], l_opp_hits);
        atomicAdd(&out_opp_cnt[k], l_opp_cnt);
        atomicAdd(&out_slow_r[k], l_slow_r * inv_lv);
        if (fast_active) atomicAdd(&out_fnorm[k], sqrtf(fmaxf(f_tot, 0.0f)) / (float)L);
    }
    if (record_cov) {
        if (i < PORTS_DIM && out_cov_x) {
            for (int q = 0; q < PORTS_DIM; ++q) atomicAdd(&out_cov_x[i * PORTS_DIM + q], sCovX[i][q]);
        }
        if (i <= H_DIM && out_cov_h) {
            for (int j = 0; j <= H_DIM; ++j) atomicAdd(&out_cov_h[i * (H_DIM + 1) + j], sCovH[i][j]);
        }
    }
}
"""
    return (header + body).encode("utf8")


def cuda_online_available(
    device: torch.device | str | None = None,
    h_dim: int = 30,
    ports_dim: int = 16,
    action_dim: int = 2,
) -> bool:
    if not torch.cuda.is_available() or not (2 <= int(h_dim) <= 31):
        return False
    dev = torch.device("cuda" if device is None else device)
    if dev.type != "cuda":
        return False
    try:
        _get_nvrtc_backend().get_online_functions(dev, int(h_dim), int(ports_dim), int(action_dim))
        return True
    except Exception:
        return False


class FusedOnlineSingleLifeRunner:
    """Zero-spill NVRTC runner for V3 Pillar 4 single-life online learning and batch eval."""

    def __init__(
        self,
        h_dim: int = 30,
        ports_dim: int = 16,
        action_dim: int = 2,
        device: torch.device | str = "cuda",
    ) -> None:
        self.h_dim = int(h_dim)
        self.ports_dim = int(ports_dim)
        self.action_dim = int(action_dim)
        self.device = torch.device(device)
        self.backend = _get_nvrtc_backend()
        _, self.fn_train, self.fn_eval = self.backend.get_online_functions(
            self.device, self.h_dim, self.ports_dim, self.action_dim
        )
        dev = self.device
        h, p, a = self.h_dim, self.ports_dim, self.action_dim
        self.out_g_wh = torch.zeros((h, h), device=dev, dtype=torch.float32)
        self.out_g_uh = torch.zeros((h, p), device=dev, dtype=torch.float32)
        self.out_g_bh = torch.zeros((h,), device=dev, dtype=torch.float32)
        self.out_g_wa = torch.zeros((a, h), device=dev, dtype=torch.float32)
        self.out_g_ba = torch.zeros((a,), device=dev, dtype=torch.float32)
        self.out_cov_x = torch.zeros((p, p), device=dev, dtype=torch.float32)
        self.out_cov_h = torch.zeros((h + 1, h + 1), device=dev, dtype=torch.float32)
        self.out_stats = torch.zeros((3,), device=dev, dtype=torch.float32)

        self.eval_cap_k = 64
        self.ev_acc = torch.zeros((self.eval_cap_k,), device=dev, dtype=torch.float32)
        self.ev_opp_hits = torch.zeros((self.eval_cap_k,), device=dev, dtype=torch.float32)
        self.ev_opp_cnt = torch.zeros((self.eval_cap_k,), device=dev, dtype=torch.float32)
        self.ev_slow_r = torch.zeros((self.eval_cap_k,), device=dev, dtype=torch.float32)
        self.ev_fnorm = torch.zeros((self.eval_cap_k,), device=dev, dtype=torch.float32)
        self.ev_cov_x = torch.zeros((p, p), device=dev, dtype=torch.float32)
        self.ev_cov_h = torch.zeros((h + 1, h + 1), device=dev, dtype=torch.float32)

    @torch.no_grad()
    def train_block(
        self,
        params: dict[str, torch.Tensor],
        state_h: torch.Tensor,
        state_h_ema: torch.Tensor,
        state_f: torch.Tensor,
        state_scalars: torch.Tensor,
        *,
        x1_ext: torch.Tensor,
        x2_ext: torch.Tensor,
        tgt: torch.Tensor,
        draws: torch.Tensor,
        shuf_r: torch.Tensor | None,
        xi1: torch.Tensor | None,
        xi2: torch.Tensor | None,
        port_perm: torch.Tensor | None = None,
        action_perm: torch.Tensor | None = None,
        sigma_eff: float = 0.20,
        eta_f: float = 3.2,
        gain: float = 2.5,
        use_slow: bool = True,
        use_fast: bool = True,
    ) -> dict[str, torch.Tensor]:
        dev = self.device
        v_n = int(tgt.shape[0])
        perm_p = port_perm.to(device=dev, dtype=torch.int32).contiguous() if port_perm is not None else None
        perm_a = action_perm.to(device=dev, dtype=torch.int32).contiguous() if action_perm is not None else None
        c_args = [
            ctypes.c_uint64(params["W_hh"].contiguous().data_ptr()),
            ctypes.c_uint64(params["U_h"].contiguous().data_ptr()),
            ctypes.c_uint64(params["b_h"].contiguous().data_ptr()),
            ctypes.c_uint64(params["W_ah"].contiguous().data_ptr()),
            ctypes.c_uint64(params["b_a"].contiguous().data_ptr()),
            ctypes.c_uint64(params["tau_h"].contiguous().data_ptr()),
            ctypes.c_uint64(state_h.data_ptr()),
            ctypes.c_uint64(state_h_ema.data_ptr()),
            ctypes.c_uint64(state_f.data_ptr()),
            ctypes.c_uint64(state_scalars.data_ptr()),
            ctypes.c_uint64(x1_ext.contiguous().data_ptr()),
            ctypes.c_uint64(x2_ext.contiguous().data_ptr()),
            ctypes.c_uint64(tgt.to(dtype=torch.int32).contiguous().data_ptr()),
            ctypes.c_uint64(draws.contiguous().data_ptr()),
            ctypes.c_uint64(shuf_r.contiguous().data_ptr() if shuf_r is not None else 0),
            ctypes.c_uint64(xi1.contiguous().data_ptr() if xi1 is not None else 0),
            ctypes.c_uint64(xi2.contiguous().data_ptr() if xi2 is not None else 0),
            ctypes.c_uint64(perm_p.data_ptr() if perm_p is not None else 0),
            ctypes.c_uint64(perm_a.data_ptr() if perm_a is not None else 0),
            ctypes.c_uint64(self.out_g_wh.data_ptr()),
            ctypes.c_uint64(self.out_g_uh.data_ptr()),
            ctypes.c_uint64(self.out_g_bh.data_ptr()),
            ctypes.c_uint64(self.out_g_wa.data_ptr()),
            ctypes.c_uint64(self.out_g_ba.data_ptr()),
            ctypes.c_uint64(self.out_cov_x.data_ptr()),
            ctypes.c_uint64(self.out_cov_h.data_ptr()),
            ctypes.c_uint64(self.out_stats.data_ptr()),
            ctypes.c_int(v_n),
            ctypes.c_float(float(sigma_eff)),
            ctypes.c_float(float(eta_f)),
            ctypes.c_float(float(gain)),
            ctypes.c_int(1 if use_slow else 0),
            ctypes.c_int(1 if use_fast else 0),
        ]
        _launch(self.backend, self.fn_train, (1, 1, 1), (32, 1, 1), c_args, dev)
        return {
            "g_Wh": self.out_g_wh,
            "g_Uh": self.out_g_uh,
            "g_bh": self.out_g_bh,
            "g_Wa": self.out_g_wa,
            "g_ba": self.out_g_ba,
            "cov_x": self.out_cov_x,
            "cov_h": self.out_cov_h,
            "ep_r_sum": self.out_stats[0],
            "ep_slow_r_sum": self.out_stats[1],
            "ep_hits": self.out_stats[2],
        }

    @torch.no_grad()
    def eval_batch(
        self,
        params_k: dict[str, torch.Tensor],
        *,
        x1_ext: torch.Tensor,
        x2_ext: torch.Tensor,
        tgt: torch.Tensor,
        is_opp: torch.Tensor,
        draws: torch.Tensor,
        port_perm: torch.Tensor | None = None,
        action_perm: torch.Tensor | None = None,
        eta_f: float = 3.2,
        gain: float = 2.5,
        use_fast: bool = True,
        ablate: str | None = None,
        collect_cov: bool = False,
    ) -> dict[str, torch.Tensor]:
        if ablate not in (None, "zero_F", "zero_h_delay"):
            raise ValueError(f"Unsupported ablation {ablate!r}")
        dev = self.device
        cur_k = int(params_k["W_hh"].shape[0])
        if cur_k > self.eval_cap_k:
            self.eval_cap_k = cur_k
            self.ev_acc = torch.zeros((cur_k,), device=dev, dtype=torch.float32)
            self.ev_opp_hits = torch.zeros((cur_k,), device=dev, dtype=torch.float32)
            self.ev_opp_cnt = torch.zeros((cur_k,), device=dev, dtype=torch.float32)
            self.ev_slow_r = torch.zeros((cur_k,), device=dev, dtype=torch.float32)
            self.ev_fnorm = torch.zeros((cur_k,), device=dev, dtype=torch.float32)
        self.ev_acc[:cur_k].zero_()
        self.ev_opp_hits[:cur_k].zero_()
        self.ev_opp_cnt[:cur_k].zero_()
        self.ev_slow_r[:cur_k].zero_()
        self.ev_fnorm[:cur_k].zero_()
        if collect_cov:
            self.ev_cov_x.zero_()
            self.ev_cov_h.zero_()

        perm_p = port_perm.to(device=dev, dtype=torch.int32).contiguous() if port_perm is not None else None
        perm_a = action_perm.to(device=dev, dtype=torch.int32).contiguous() if action_perm is not None else None
        lives, visits = int(tgt.shape[0]), int(tgt.shape[1])
        ablate_code = 0 if ablate is None else (1 if ablate == "zero_F" else 2)

        c_args = [
            ctypes.c_uint64(params_k["W_hh"].contiguous().data_ptr()),
            ctypes.c_uint64(params_k["U_h"].contiguous().data_ptr()),
            ctypes.c_uint64(params_k["b_h"].contiguous().data_ptr()),
            ctypes.c_uint64(params_k["W_ah"].contiguous().data_ptr()),
            ctypes.c_uint64(params_k["b_a"].contiguous().data_ptr()),
            ctypes.c_uint64(params_k["tau_h"].contiguous().data_ptr()),
            ctypes.c_uint64(perm_p.data_ptr() if perm_p is not None else 0),
            ctypes.c_uint64(perm_a.data_ptr() if perm_a is not None else 0),
            ctypes.c_uint64(x1_ext.contiguous().data_ptr()),
            ctypes.c_uint64(x2_ext.contiguous().data_ptr()),
            ctypes.c_uint64(tgt.to(dtype=torch.int32).contiguous().data_ptr()),
            ctypes.c_uint64(is_opp.to(dtype=torch.int32).contiguous().data_ptr()),
            ctypes.c_uint64(draws.contiguous().data_ptr()),
            ctypes.c_uint64(self.ev_acc.data_ptr()),
            ctypes.c_uint64(self.ev_opp_hits.data_ptr()),
            ctypes.c_uint64(self.ev_opp_cnt.data_ptr()),
            ctypes.c_uint64(self.ev_slow_r.data_ptr()),
            ctypes.c_uint64(self.ev_fnorm.data_ptr()),
            ctypes.c_uint64(self.ev_cov_x.data_ptr() if collect_cov else 0),
            ctypes.c_uint64(self.ev_cov_h.data_ptr() if collect_cov else 0),
            ctypes.c_int(lives),
            ctypes.c_int(visits),
            ctypes.c_float(float(eta_f)),
            ctypes.c_float(float(gain)),
            ctypes.c_int(1 if use_fast else 0),
            ctypes.c_int(ablate_code),
            ctypes.c_int(1 if collect_cov else 0),
        ]
        _launch(self.backend, self.fn_eval, (lives, cur_k, 1), (32, 1, 1), c_args, dev)
        out = {
            "acc": self.ev_acc[:cur_k].clone(),
            "opp_acc": self.ev_opp_hits[:cur_k] / self.ev_opp_cnt[:cur_k].clamp_min(1.0),
            "slow_r": self.ev_slow_r[:cur_k].clone(),
            "mean_F_norm": self.ev_fnorm[:cur_k].clone(),
        }
        if collect_cov:
            out["cov_x"] = self.ev_cov_x.clone()
            out["cov_h"] = self.ev_cov_h.clone()
        return out

