"""Zero-dependency NVRTC fused CUDA kernel for clean-sheet 4-equation `genomic-agent-v3`.

Reuses the archived `_NVRTCBackend` pattern (`archive/pre-v3-2026-12-01`) directly against
PyTorch's bundled `nvrtc64_*.dll` and driver `nvcuda.dll` with CUBIN/PTX disk caching.
Runs one full tick (Equation 3a sensory surprise, Equations 2 & 3b-c true single-pass
continuous autonomous ODE over K microsteps, Equation 4 birth-fixed 1/fan-in plasticity &
scalar `v_0`, pure synaptic readout, and sensory prediction) in a single kernel launch.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
from pathlib import Path
import tempfile

import torch


class _NVRTCBackend:
    """Thin ctypes bindings to PyTorch's `nvrtc64_*.dll` and driver `nvcuda.dll` with CUBIN/PTX cache."""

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
        self.v3_modules: dict[int, tuple[ctypes.c_void_p, ctypes.c_void_p]] = {}

    def _active_cache_dir(self) -> Path | None:
        if os.environ.get("AGI_NVRTC_DISABLE_CACHE", "").strip() == "1":
            return None
        env_cache = os.environ.get("AGI_NVRTC_CACHE_DIR", "").strip()
        if env_cache:
            return Path(env_cache)
        return self.cache_dir

    def _load_image_and_function(self, raw_bytes: bytes, fn_name: bytes) -> tuple[ctypes.c_void_p, ctypes.c_void_p]:
        buf = ctypes.create_string_buffer(raw_bytes, len(raw_bytes))
        mod = ctypes.c_void_p()
        rc_mod = self.nvcuda.cuModuleLoadData(ctypes.byref(mod), ctypes.cast(buf, ctypes.c_void_p))
        if rc_mod != 0:
            raise RuntimeError(f"cuModuleLoadData failed: rc={rc_mod}")
        fn = ctypes.c_void_p()
        rc_fn = self.nvcuda.cuModuleGetFunction(ctypes.byref(fn), mod, fn_name)
        if rc_fn != 0:
            raise RuntimeError(f"cuModuleGetFunction({fn_name!r}) failed: rc={rc_fn}")
        return mod, fn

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

    def _compile_and_load(self, dev_idx: int, src: bytes, unit_name: bytes, fn_name: bytes) -> tuple[ctypes.c_void_p, ctypes.c_void_p]:
        with torch.cuda.device(dev_idx):
            torch.empty(1, device=torch.device("cuda", dev_idx))
            props = torch.cuda.get_device_properties(dev_idx)
            sm_tag = f"sm_{props.major}{props.minor}"
            cuda_ver = str(torch.version.cuda or "unknown")
            cache_dir = self._active_cache_dir()
            cache_key = None
            if cache_dir is not None:
                cache_key = hashlib.sha256(f"{self.nvrtc_name}|{cuda_ver}|{sm_tag}|".encode("ascii") + src).hexdigest()[:32]
                for ext in (".cubin", ".ptx"):
                    cpath = cache_dir / f"{cache_key}{ext}"
                    if cpath.is_file():
                        try:
                            raw_cached = cpath.read_bytes()
                            if raw_cached:
                                loaded = self._load_image_and_function(raw_cached, fn_name)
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

            loaded = self._load_image_and_function(raw_bytes, fn_name)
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

    def get_v3_step_fn(self, device: torch.device) -> ctypes.c_void_p:
        dev_idx = 0 if device.index is None else int(device.index)
        if dev_idx not in self.v3_modules:
            src = _V3_STEP_KERNEL_SRC.encode("ascii")
            mod, fn = self._compile_and_load(dev_idx, src, b"v3_step_fused.cu", b"v3_step_fused_kernel")
            self.v3_modules[dev_idx] = (mod, fn)
        return self.v3_modules[dev_idx][1]


_BACKEND: _NVRTCBackend | None = None


def get_nvrtc_backend() -> _NVRTCBackend:
    global _BACKEND
    if _BACKEND is None:
        _BACKEND = _NVRTCBackend()
    return _BACKEND


_V3_STEP_KERNEL_SRC = r"""
#define MAX_P 32
#define MAX_N 128
#define MAX_A 16
#define MAX_V (MAX_P + MAX_N + MAX_A)

__device__ __forceinline__ float dev_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float smooth_sat(float x, float core) {
    float ax = fabsf(x);
    if (ax > core) {
        float sg = (x >= 0.0f) ? 1.0f : -1.0f;
        return sg * (core + tanhf(fmaxf(0.0f, ax - core)));
    }
    return x;
}

__device__ __forceinline__ float sorted_sum(float* vals, int count) {
    for (int i = 1; i < count; ++i) {
        float key = vals[i];
        int j = i - 1;
        while (j >= 0 && vals[j] > key) {
            vals[j + 1] = vals[j];
            --j;
        }
        vals[j + 1] = key;
    }
    float acc = 0.0f;
    for (int i = 0; i < count; ++i) {
        acc += vals[i];
    }
    return acc;
}

extern "C" __global__ void v3_step_fused_kernel(
    int B,
    int P,
    int N,
    int A,
    int V,
    int t_step,
    int k_substeps,
    int plastic,
    int use_world_pred,
    int deterministic,
    int has_gumbel,
    int has_pred_err_override,
    int has_lesion,
    int has_homo_mlp,
    const float* __restrict__ x_t,
    const float* __restrict__ prev_reward,
    const float* __restrict__ gumbel_noise,
    const float* __restrict__ pred_err_override,
    const float* __restrict__ lesion_mask,
    float* __restrict__ h,
    float* __restrict__ h_avg,
    float* __restrict__ b_homeo,
    float* __restrict__ m,
    float* __restrict__ m_bar,
    float* __restrict__ v_0,
    float* __restrict__ err_var_ema,
    float* __restrict__ W_delta,
    float* __restrict__ W_eff,
    float* __restrict__ E_trace,
    float* __restrict__ prev_x_pred,
    float* __restrict__ prev_h_tilde,
    float* __restrict__ prev_action_onehot,
    float* __restrict__ prev_v,
    const float* __restrict__ W_init,
    const float* __restrict__ struct_mask,
    const float* __restrict__ axon_mask,
    const float* __restrict__ inv_fan,
    const float* __restrict__ r_mem,
    const float* __restrict__ p_exc,
    const float* __restrict__ p_inh,
    const float* __restrict__ homeo_target,
    const float* __restrict__ homeo_rate,
    const float* __restrict__ base_drive,
    const float* __restrict__ exc_gain,
    const float* __restrict__ ampa_max,
    const float* __restrict__ shunt_gain,
    const float* __restrict__ mod_emit_i,
    const float* __restrict__ mod_rec_i,
    const float* __restrict__ elig_lambda,
    const float* __restrict__ decay_loss_logit,
    const float* __restrict__ decay_loss,
    const float* __restrict__ eta_base,
    const float* __restrict__ oja_decay,
    const float* __restrict__ b_plast,
    const float* __restrict__ edge_mod_gain,
    const float* __restrict__ mod_rate,
    const float* __restrict__ mod_proj,
    const float* __restrict__ mod_bias,
    const float* __restrict__ gamma_arr,
    const float* __restrict__ v_base_lr_arr,
    const float* __restrict__ h_avg_rate_arr,
    const float* __restrict__ action_temp_arr,
    const float* __restrict__ temp_mod_w,
    const float* __restrict__ mod_desens_rate_arr,
    const float* __restrict__ surp_scale_arr,
    const float* __restrict__ surp_var_rate_arr,
    const float* __restrict__ hm_w1,
    const float* __restrict__ hm_b1,
    const float* __restrict__ hm_w2,
    const float* __restrict__ hm_b2,
    const float* __restrict__ hm_rg,
    const float* __restrict__ he_w1,
    const float* __restrict__ he_b1,
    const float* __restrict__ he_w2,
    const float* __restrict__ he_b2,
    const float* __restrict__ he_rg,
    long long* __restrict__ action_out,
    float* __restrict__ pred_mse_out,
    float* __restrict__ logits_out,
    float* __restrict__ shunt_mean_out
) {
    int b = (int)blockIdx.x;
    if (b >= B) return;
    int tid = (int)threadIdx.x;
    int VV = V * V;
    int base_vv = b * VV;

    __shared__ float s_x[MAX_P];
    __shared__ float s_err_var[MAX_P];
    __shared__ float s_pred_err[MAX_P];
    __shared__ float s_prev_a[MAX_A];
    __shared__ float s_q[MAX_A];
    __shared__ float s_pi[MAX_A];

    __shared__ float s_h[MAX_N];
    __shared__ float s_h_avg[MAX_N];
    __shared__ float s_b_homeo[MAX_N];
    __shared__ float s_prev_ht[MAX_N];
    __shared__ float s_ht_k[MAX_N];
    __shared__ float s_ht_new[MAX_N];
    __shared__ float s_lmask[MAX_N];
    __shared__ float s_rmem[MAX_N];
    __shared__ float s_pexc[MAX_N];
    __shared__ float s_pinh[MAX_N];
    __shared__ float s_excgain[MAX_N];
    __shared__ float s_ampamax[MAX_N];
    __shared__ float s_shuntgain[MAX_N];
    __shared__ float s_iext[MAX_N];
    __shared__ float s_shunt_accum[MAX_N];

    __shared__ float s_m[3];
    __shared__ float s_mb[3];
    __shared__ float s_dm[3];
    __shared__ float s_phi[5];
    __shared__ float s_scalars[8]; // 0=surp, 1=delta_last, 2=prev_v, 3=v_0, 4=chosen_act, 5=pred_mse
    __shared__ float s_rpre[MAX_V];
    __shared__ float s_psi[MAX_V];
    __shared__ float s_red[6][MAX_N];

    if (tid < P) {
        s_x[tid] = x_t[b * P + tid];
        s_err_var[tid] = err_var_ema[b * P + tid];
    }
    if (tid < A) {
        s_prev_a[tid] = prev_action_onehot[b * A + tid];
    }
    if (tid < N) {
        int bn = b * N + tid;
        float lm = has_lesion ? lesion_mask[bn] : 1.0f;
        s_lmask[tid] = lm;
        s_h[tid] = h[bn] * lm;
        s_h_avg[tid] = h_avg[bn];
        s_b_homeo[tid] = b_homeo[bn];
        s_prev_ht[tid] = prev_h_tilde[bn];
        s_rmem[tid] = r_mem[bn];
        s_pexc[tid] = p_exc[bn];
        s_pinh[tid] = p_inh[bn];
        s_excgain[tid] = exc_gain[bn];
        s_ampamax[tid] = ampa_max[bn];
        s_shuntgain[tid] = shunt_gain[bn];
        s_shunt_accum[tid] = 0.0f;
    }
    if (tid < 3) {
        s_m[tid] = m[b * 3 + tid];
        s_mb[tid] = m_bar[b * 3 + tid];
        s_dm[tid] = s_m[tid] - s_mb[tid];
    }
    if (tid == 0) {
        s_scalars[1] = 0.0f;
        s_scalars[2] = prev_v[b];
        s_scalars[3] = v_0[b];
    }
    __syncthreads();

    // 1. Equation 3a: Precision-weighted sensory surprise (sorted FP32 reduction)
    if (tid == 0) {
        if (use_world_pred && t_step > 0) {
            float pe2[MAX_P];
            float ratio[MAX_P];
            float sv_rate = surp_var_rate_arr[b];
            for (int j = 0; j < P; ++j) {
                float pe = has_pred_err_override
                    ? pred_err_override[b * P + j]
                    : (s_x[j] - prev_x_pred[b * P + j]);
                s_pred_err[j] = pe;
                float e2 = pe * pe;
                pe2[j] = e2;
                ratio[j] = e2 / (s_err_var[j] + 0.02f);
                err_var_ema[b * P + j] = (1.0f - sv_rate) * s_err_var[j] + sv_rate * e2;
            }
            float mse = sorted_sum(pe2, P) / (float)P;
            float surp_raw = sorted_sum(ratio, P) / (float)P;
            s_scalars[0] = tanhf(0.4f * surp_scale_arr[b] * surp_raw);
            s_scalars[5] = mse;
            pred_mse_out[b] = mse;
        } else {
            for (int j = 0; j < P; ++j) {
                s_pred_err[j] = 0.0f;
            }
            s_scalars[0] = 0.0f;
            s_scalars[5] = 0.0f;
            pred_mse_out[b] = 0.0f;
        }
    }
    __syncthreads();

    // 2. Compute external sensory + efference + resting current (constant over tick)
    if (tid < N) {
        int bn = b * N + tid;
        int row = base_vv + (P + tid) * V;
        float tmp_p[MAX_P];
        for (int j = 0; j < P; ++j) {
            tmp_p[j] = W_eff[row + j] * s_x[j];
        }
        float sum_s = sorted_sum(tmp_p, P);

        float tmp_a[MAX_A];
        for (int j = 0; j < A; ++j) {
            tmp_a[j] = W_eff[row + P + N + j] * s_prev_a[j];
        }
        float sum_m = sorted_sum(tmp_a, A);
        s_iext[tid] = sum_s + sum_m + base_drive[bn] + s_b_homeo[tid];
    }
    __syncthreads();

    // 3. Equations 2 & 3b-c: True single-pass continuous autonomous ODE (uniform dt = 1/K, zero rewind/cutoffs)
    float dt = 1.0f / (float)k_substeps;
    float inv_sqrt_n = rsqrtf((float)N);

    for (int sub = 0; sub < k_substeps; ++sub) {
        if (tid < N) {
            float hi = s_h[tid];
            s_ht_k[tid] = (hi - s_h_avg[tid]) * s_lmask[tid];
            int em_base = (b * N + tid) * 3;
            s_red[0][tid] = hi * mod_emit_i[em_base + 0];
            s_red[1][tid] = hi * mod_emit_i[em_base + 1];
            s_red[2][tid] = hi * mod_emit_i[em_base + 2];
            if (has_homo_mlp) {
                s_red[3][tid] = hi;
                s_red[4][tid] = hi * hi;
                s_red[5][tid] = fabsf(hi);
            }
        } else {
            for (int c = 0; c < 6; ++c) s_red[c][tid] = 0.0f;
        }
        __syncthreads();

        if (tid < A) {
            int row = base_vv + (P + N + tid) * V;
            float acc = 0.0f;
            for (int j = 0; j < N; ++j) {
                acc += W_eff[row + P + j] * s_ht_k[j];
            }
            s_q[tid] = acc;
        }
        for (int stride = 64; stride > 0; stride >>= 1) {
            if (tid < stride) {
                s_red[0][tid] += s_red[0][tid + stride];
                s_red[1][tid] += s_red[1][tid + stride];
                s_red[2][tid] += s_red[2][tid + stride];
                if (has_homo_mlp) {
                    s_red[3][tid] += s_red[3][tid + stride];
                    s_red[4][tid] += s_red[4][tid + stride];
                    s_red[5][tid] += s_red[5][tid + stride];
                }
            }
            __syncthreads();
        }

        if (tid == 0) {
            float t_mod_dot = s_m[0] * temp_mod_w[b * 3 + 0]
                            + s_m[1] * temp_mod_w[b * 3 + 1]
                            + s_m[2] * temp_mod_w[b * 3 + 2];
            float t_k = action_temp_arr[b] * expf(0.8f * tanhf(t_mod_dot));
            float z_max = -1e30f;
            float z[MAX_A];
            for (int j = 0; j < A; ++j) {
                float v = s_q[j] / t_k;
                z[j] = v;
                if (v > z_max) z_max = v;
            }
            float ex_vals[MAX_A];
            float ex_sort[MAX_A];
            for (int j = 0; j < A; ++j) {
                float ev = expf(z[j] - z_max);
                ex_vals[j] = ev;
                ex_sort[j] = ev;
            }
            float denom = sorted_sum(ex_sort, A);
            float pq[MAX_A];
            for (int j = 0; j < A; ++j) {
                float qv = 2.0f * tanhf(0.5f * s_q[j]);
                pq[j] = (ex_vals[j] / denom) * qv;
            }
            float v_rel_k = sorted_sum(pq, A);
            float v_k = v_rel_k + s_scalars[3];

            float delta_k = 0.0f;
            float dmag_k = 0.0f;
            float dv_k = 0.0f;
            if (t_step > 0) {
                float pv = s_scalars[2];
                float raw_d = prev_reward[b] + gamma_arr[b] * v_k - pv;
                delta_k = fminf(3.0f, fmaxf(-3.0f, raw_d));
                dmag_k = sqrtf(delta_k * delta_k + 0.01f) - 0.1f;
                dv_k = v_k - pv;
            }
            s_scalars[1] = delta_k;
            s_phi[0] = delta_k;
            s_phi[1] = dmag_k;
            s_phi[2] = 3.0f * tanhf(v_rel_k / 3.0f);
            s_phi[3] = dv_k;
            s_phi[4] = s_scalars[0];

            float hm_out[3] = {0.0f, 0.0f, 0.0f};
            if (has_homo_mlp) {
                float h_mean = s_red[3][0] / (float)N;
                float h_var = fmaxf(0.0f, (s_red[4][0] / (float)N) - h_mean * h_mean);
                float h_std = sqrtf(h_var + 1e-6f);
                float h_abs = s_red[5][0] / (float)N;
                float feat5[5] = {h_mean, h_std, h_abs, delta_k, s_scalars[0]};
                float hid8[8];
                int w1b = b * 40;
                int b1b = b * 8;
                for (int r = 0; r < 8; ++r) {
                    float ssum = hm_b1[b1b + r];
                    for (int c = 0; c < 5; ++c) ssum += hm_w1[w1b + r * 5 + c] * feat5[c];
                    hid8[r] = tanhf(ssum);
                }
                int w2b = b * 24;
                int b2b = b * 3;
                float rg = hm_rg[b];
                for (int o = 0; o < 3; ++o) {
                    float osum = hm_b2[b2b + o];
                    for (int r = 0; r < 8; ++r) osum += hm_w2[w2b + o * 8 + r] * hid8[r];
                    hm_out[o] = rg * osum;
                }
            }

            float dk_mb = expf(fmaxf(-25.0f, -mod_desens_rate_arr[b] * dt));
            for (int k = 0; k < 3; ++k) {
                float m_pop = s_red[k][0] * inv_sqrt_n;
                int p_off = (b * 3 + k) * 5;
                float m_pdot = mod_proj[p_off + 0] * s_phi[0]
                             + mod_proj[p_off + 1] * s_phi[1]
                             + mod_proj[p_off + 2] * s_phi[2]
                             + mod_proj[p_off + 3] * s_phi[3]
                             + mod_proj[p_off + 4] * s_phi[4];
                float m_drv = m_pop + m_pdot + mod_bias[b * 3 + k] + hm_out[k];
                float dk_m = expf(fmaxf(-25.0f, -mod_rate[b * 3 + k] * dt));
                float mk = dk_m * s_m[k] + (1.0f - dk_m) * tanhf(m_drv);
                float dmk = mk - s_mb[k];
                float mbk = dk_mb * s_mb[k] + (1.0f - dk_mb) * mk;
                s_m[k] = mk;
                s_dm[k] = dmk;
                s_mb[k] = mbk;
            }
        }
        __syncthreads();

        if (tid < N) {
            int mr_base = (b * N + tid) * 3;
            float i_mod = s_dm[0] * mod_rec_i[mr_base + 0]
                        + s_dm[1] * mod_rec_i[mr_base + 1]
                        + s_dm[2] * mod_rec_i[mr_base + 2];
            int row = base_vv + (P + tid) * V;
            float ie = 0.0f;
            float ii = 0.0f;
            float ish = 0.0f;
            for (int j = 0; j < N; ++j) {
                float w = W_eff[row + P + j];
                float hj = s_h[j];
                if (w > 0.0f) ie += s_pexc[j] * w * hj;
                if (w < 0.0f) {
                    float wn = -s_pinh[j] * w;
                    ii += wn * hj;
                    ish += wn * (hj * hj);
                }
            }
            float ge = s_ampamax[tid] * tanhf(fmaxf(0.0f, s_excgain[tid] * (s_iext[tid] + ie + i_mod - ii)));
            float gsh = s_shuntgain[tid] * ish;
            s_shunt_accum[tid] += gsh * dt;
            float rtot = fmaxf(1e-4f, s_rmem[tid] + ge + gsh);
            float dkh = expf(fmaxf(-25.0f, -dt * rtot));
            s_ht_new[tid] = (dkh * s_h[tid] + (ge / rtot) * (1.0f - dkh)) * s_lmask[tid];
        }
        __syncthreads();
        if (tid < N) {
            s_h[tid] = s_ht_new[tid];
        }
        __syncthreads();
    }

    // End-of-step homeostasis & de-meaned local firing rate
    if (tid < N) {
        int bn = b * N + tid;
        float h_cur = s_h[tid];
        float h_rate = h_avg_rate_arr[b];
        float ha_new = (1.0f - h_rate) * s_h_avg[tid] + h_rate * h_cur;
        float bh_new = smooth_sat(s_b_homeo[tid] + homeo_rate[bn] * (homeo_target[bn] - ha_new), 1.5f);
        float ht_new = (h_cur - ha_new) * s_lmask[tid];
        s_h_avg[tid] = ha_new;
        s_b_homeo[tid] = bh_new;
        s_ht_new[tid] = ht_new;
        h[bn] = h_cur;
        h_avg[bn] = ha_new;
        b_homeo[bn] = bh_new;
        prev_h_tilde[bn] = ht_new;
    }

    // Build shared pre/post activity vectors across all V=P+N+A vertices
    if (tid < P) {
        s_rpre[tid] = s_x[tid];
        s_psi[tid] = s_pred_err[tid];
    }
    if (tid < N) {
        s_rpre[P + tid] = s_prev_ht[tid];
    }
    if (tid < A) {
        s_rpre[P + N + tid] = s_prev_a[tid];
        s_psi[P + N + tid] = s_prev_a[tid];
    }
    __syncthreads();
    if (tid < N) {
        s_psi[P + tid] = s_ht_new[tid];
    }
    __syncthreads();

    // 4. Equation 4: Single unified birth-fixed 1/fan-in 3-factor plasticity + scalar v_0
    if (plastic && t_step > 0) {
        float m0 = s_m[0], m1 = s_m[1], m2 = s_m[2];
        for (int idx = tid; idx < VV; idx += blockDim.x) {
            int gidx = base_vv + idx;
            float smask = struct_mask[gidx];
            if (smask == 0.0f) {
                E_trace[gidx] = 0.0f;
                W_delta[gidx] = 0.0f;
                W_eff[gidx] = W_init[gidx] * axon_mask[gidx];
                continue;
            }
            int u = idx / V;
            int v = idx - u * V;
            float psi_u = s_psi[u];
            float r_v = s_rpre[v];
            float outer = psi_u * r_v;
            float lam = elig_lambda[gidx];
            float et_new = (lam * E_trace[gidx] + (1.0f - lam) * outer) * smask;
            E_trace[gidx] = et_new;

            int em_off = gidx * 3;
            float mu = b_plast[gidx]
                     + edge_mod_gain[em_off + 0] * m0
                     + edge_mod_gain[em_off + 1] * m1
                     + edge_mod_gain[em_off + 2] * m2;
            float dec_eff = decay_loss[gidx];

            if (has_homo_mlp) {
                float wd_old = W_delta[gidx];
                float feat7[7] = {et_new, outer, wd_old, inv_fan[gidx], m0, m1, m2};
                float eh10[10];
                int ew1b = b * 70;
                int eb1b = b * 10;
                for (int r = 0; r < 10; ++r) {
                    float esum = he_b1[eb1b + r];
                    for (int c = 0; c < 7; ++c) esum += he_w1[ew1b + r * 7 + c] * feat7[c];
                    eh10[r] = tanhf(esum);
                }
                int ew2b = b * 20;
                int eb2b = b * 2;
                float eo0 = he_b2[eb2b + 0];
                float eo1 = he_b2[eb2b + 1];
                for (int r = 0; r < 10; ++r) {
                    eo0 += he_w2[ew2b + r] * eh10[r];
                    eo1 += he_w2[ew2b + 10 + r] * eh10[r];
                }
                float rge = he_rg[b];
                mu += rge * eo0;
                dec_eff = 0.001f + 0.449f * dev_sigmoid(decay_loss_logit[gidx] + rge * eo1);
            }

            float mu_abs = sqrtf(mu * mu + 1e-4f) - 1e-2f;
            float ret_eff = expf(fmaxf(-25.0f, -mu_abs * (dec_eff + oja_decay[gidx] * (psi_u * psi_u))));
            float wd_raw = ret_eff * W_delta[gidx] + eta_base[gidx] * mu * et_new;
            float wd_new = smooth_sat(wd_raw, 2.0f) * smask;
            W_delta[gidx] = wd_new;
            W_eff[gidx] = (W_init[gidx] + wd_new) * axon_mask[gidx];
        }

        if (tid == 0) {
            float v0_new = smooth_sat(s_scalars[3] + v_base_lr_arr[b] * s_scalars[1], 2.5f);
            s_scalars[3] = v0_new;
            v_0[b] = v0_new;
        }
        __syncthreads();
    }

    // 5. Equation 3d: Pure synaptic policy readout on updated W_eff
    if (tid < A) {
        int row = base_vv + (P + N + tid) * V;
        float acc = 0.0f;
        for (int j = 0; j < N; ++j) {
            acc += W_eff[row + P + j] * s_ht_new[j];
        }
        s_q[tid] = acc;
        logits_out[b * A + tid] = acc;
    }
    __syncthreads();

    if (tid == 0) {
        float t_mod_dot = s_m[0] * temp_mod_w[b * 3 + 0]
                        + s_m[1] * temp_mod_w[b * 3 + 1]
                        + s_m[2] * temp_mod_w[b * 3 + 2];
        float t_cur = action_temp_arr[b] * expf(0.8f * tanhf(t_mod_dot));
        float z[MAX_A];
        float z_max = -1e30f;
        for (int j = 0; j < A; ++j) {
            float v = s_q[j] / t_cur;
            z[j] = v;
            if (v > z_max) z_max = v;
        }
        float ex_vals[MAX_A];
        float ex_sort[MAX_A];
        float shifted[MAX_A];
        for (int j = 0; j < A; ++j) {
            float sh = z[j] - z_max;
            shifted[j] = sh;
            float ev = expf(sh);
            ex_vals[j] = ev;
            ex_sort[j] = ev;
        }
        float denom = sorted_sum(ex_sort, A);
        float log_denom = logf(denom);
        float pq[MAX_A];
        for (int j = 0; j < A; ++j) {
            float pj = ex_vals[j] / denom;
            s_pi[j] = pj;
            float qv = 2.0f * tanhf(0.5f * s_q[j]);
            pq[j] = pj * qv;
        }
        float v_new = sorted_sum(pq, A) + s_scalars[3];

        int chosen = 0;
        float best_val = -1e30f;
        for (int j = 0; j < A; ++j) {
            float score = deterministic
                ? z[j]
                : (shifted[j] - log_denom + (has_gumbel ? gumbel_noise[b * A + j] : 0.0f));
            if (score > best_val) {
                best_val = score;
                chosen = j;
            }
        }
        s_scalars[4] = (float)chosen;
        action_out[b] = (long long)chosen;
        prev_v[b] = v_new;
        for (int k = 0; k < 3; ++k) {
            m[b * 3 + k] = s_m[k];
            m_bar[b * 3 + k] = s_mb[k];
        }
        float sh_sum = 0.0f;
        for (int j = 0; j < N; ++j) sh_sum += s_shunt_accum[j];
        shunt_mean_out[b] = sh_sum / (float)N;
    }
    __syncthreads();

    int chosen_act = (int)(s_scalars[4] + 0.5f);
    if (tid < A) {
        float aoh = (tid == chosen_act) ? 1.0f : 0.0f;
        s_prev_a[tid] = aoh;
        prev_action_onehot[b * A + tid] = aoh;
    }
    __syncthreads();

    if (tid < P) {
        if (use_world_pred) {
            int row = base_vv + tid * V;
            float acc_i = 0.0f;
            for (int j = 0; j < N; ++j) {
                acc_i += W_eff[row + P + j] * s_ht_new[j];
            }
            float tmp_m[MAX_A];
            for (int j = 0; j < A; ++j) {
                tmp_m[j] = (j == chosen_act) ? W_eff[row + P + N + j] : 0.0f;
            }
            prev_x_pred[b * P + tid] = acc_i + sorted_sum(tmp_m, A);
        } else {
            prev_x_pred[b * P + tid] = 0.0f;
        }
    }
}
"""


def nvrtc_step_v3_batch(
    *,
    b_size: int,
    port_dim: int,
    num_neurons: int,
    action_dim: int,
    t_step: int,
    k_substeps: int,
    plastic: bool,
    use_world_pred: bool,
    deterministic: bool,
    x_t: torch.Tensor,
    prev_reward: torch.Tensor,
    gumbel_noise: torch.Tensor | None,
    pred_err_override: torch.Tensor | None,
    lesion_mask: torch.Tensor | None,
    state_bufs: dict[str, torch.Tensor],
    param_bufs: dict[str, torch.Tensor],
    out_bufs: dict[str, torch.Tensor],
) -> None:
    """Launch one fused CUDA tick across all `B` organisms in `torch.no_grad()`."""
    if port_dim > 32 or num_neurons > 128 or action_dim > 16:
        raise ValueError(
            f"Unsupported NVRTC dims (P={port_dim}<=32, N={num_neurons}<=128, A={action_dim}<=16)"
        )
    if (not deterministic) and (gumbel_noise is None):
        raise ValueError("nvrtc_step_v3_batch requires gumbel_noise when deterministic=False")
    dev = x_t.device
    backend = get_nvrtc_backend()
    fn = backend.get_v3_step_fn(dev)
    v_tot = port_dim + num_neurons + action_dim

    has_gumbel = 1 if gumbel_noise is not None else 0
    has_pe_ov = 1 if pred_err_override is not None else 0
    has_les = 1 if lesion_mask is not None else 0
    has_hm = 1 if param_bufs.get("hm_w1") is not None else 0

    def _ptr(t: torch.Tensor | None) -> ctypes.c_void_p:
        return ctypes.c_void_p(0 if t is None else int(t.data_ptr()))

    args = [
        ctypes.c_int(int(b_size)),
        ctypes.c_int(int(port_dim)),
        ctypes.c_int(int(num_neurons)),
        ctypes.c_int(int(action_dim)),
        ctypes.c_int(int(v_tot)),
        ctypes.c_int(int(t_step)),
        ctypes.c_int(int(max(1, k_substeps))),
        ctypes.c_int(1 if plastic else 0),
        ctypes.c_int(1 if use_world_pred else 0),
        ctypes.c_int(1 if deterministic else 0),
        ctypes.c_int(has_gumbel),
        ctypes.c_int(has_pe_ov),
        ctypes.c_int(has_les),
        ctypes.c_int(has_hm),
        _ptr(x_t),
        _ptr(prev_reward),
        _ptr(gumbel_noise),
        _ptr(pred_err_override),
        _ptr(lesion_mask),
        _ptr(state_bufs["h"]),
        _ptr(state_bufs["h_avg"]),
        _ptr(state_bufs["b_homeo"]),
        _ptr(state_bufs["m"]),
        _ptr(state_bufs["m_bar"]),
        _ptr(state_bufs["v_0"]),
        _ptr(state_bufs["err_var_ema"]),
        _ptr(state_bufs["W_delta"]),
        _ptr(state_bufs["W_eff"]),
        _ptr(state_bufs["E_trace"]),
        _ptr(state_bufs["prev_x_pred"]),
        _ptr(state_bufs["prev_h_tilde"]),
        _ptr(state_bufs["prev_action_onehot"]),
        _ptr(state_bufs["prev_v"]),
        _ptr(param_bufs["W_init"]),
        _ptr(param_bufs["struct_mask"]),
        _ptr(param_bufs["axon_mask"]),
        _ptr(param_bufs["inv_fan"]),
        _ptr(param_bufs["r_mem"]),
        _ptr(param_bufs["p_exc"]),
        _ptr(param_bufs["p_inh"]),
        _ptr(param_bufs["homeo_target"]),
        _ptr(param_bufs["homeo_rate"]),
        _ptr(param_bufs["base_drive"]),
        _ptr(param_bufs["exc_gain"]),
        _ptr(param_bufs["ampa_max"]),
        _ptr(param_bufs["shunt_gain"]),
        _ptr(param_bufs["mod_emit_i"]),
        _ptr(param_bufs["mod_rec_i"]),
        _ptr(param_bufs["elig_lambda"]),
        _ptr(param_bufs["decay_loss_logit"]),
        _ptr(param_bufs["decay_loss"]),
        _ptr(param_bufs["eta_base"]),
        _ptr(param_bufs["oja_decay"]),
        _ptr(param_bufs["b_plast"]),
        _ptr(param_bufs["edge_mod_gain"]),
        _ptr(param_bufs["mod_rate"]),
        _ptr(param_bufs["mod_proj"]),
        _ptr(param_bufs["mod_bias"]),
        _ptr(param_bufs["gamma"]),
        _ptr(param_bufs["v_base_lr"]),
        _ptr(param_bufs["h_avg_rate"]),
        _ptr(param_bufs["action_temp"]),
        _ptr(param_bufs["temp_mod_w"]),
        _ptr(param_bufs["mod_desens_rate"]),
        _ptr(param_bufs["surp_scale"]),
        _ptr(param_bufs["surp_var_rate"]),
        _ptr(param_bufs.get("hm_w1")),
        _ptr(param_bufs.get("hm_b1")),
        _ptr(param_bufs.get("hm_w2")),
        _ptr(param_bufs.get("hm_b2")),
        _ptr(param_bufs.get("hm_rg")),
        _ptr(param_bufs.get("he_w1")),
        _ptr(param_bufs.get("he_b1")),
        _ptr(param_bufs.get("he_w2")),
        _ptr(param_bufs.get("he_b2")),
        _ptr(param_bufs.get("he_rg")),
        _ptr(out_bufs["action"]),
        _ptr(out_bufs["pred_mse"]),
        _ptr(out_bufs["logits"]),
        _ptr(out_bufs["shunt_mean"]),
    ]
    arg_ptrs = (ctypes.c_void_p * len(args))(*[ctypes.cast(ctypes.byref(a), ctypes.c_void_p) for a in args])
    stream_ptr = ctypes.c_void_p(int(torch.cuda.current_stream(dev).cuda_stream))
    rc = backend.nvcuda.cuLaunchKernel(
        fn,
        int(b_size), 1, 1,
        128, 1, 1,
        0,
        stream_ptr,
        arg_ptrs,
        None,
    )
    if rc != 0:
        raise RuntimeError(f"cuLaunchKernel(v3_step_fused_kernel) failed: rc={rc}")
