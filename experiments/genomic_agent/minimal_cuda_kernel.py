"""Self-contained NVRTC fused CUDA kernel for the minimal non-bio adaptive graph study.

Implements a single-pass discrete-time (K=1) pure-FP32 graph tick in one CUDA
kernel launch per world step:
  - Pure unified vertex layout V = P + N + A (no auxiliary value or bias nodes):
      S = [0, P)
      I = [P, P + N)
      M = [P + N, P + N + A)
  - Bit-exact inline insertion-sort summation over S (P<=32) and M (A<=16)
    for exact FP32 dual-permutation equivariance (S and M).
  - Scaffold-preserving W_eff = W_init + W_d (decaying only plastic W_d -> 0,
    with optional single_w mode for controlled ablation), pure sensory-drive
    local gate |s_sum_i|, and zero-param pure synaptic self-value + scalar v_0.
  - Strictly causal outer-product traces recorded at the end of tick t (and
    reconstructed identically from prev/prev2 buffers when use_elig=False).
"""

from __future__ import annotations

import ctypes
import hashlib
import os
from pathlib import Path
import tempfile
from typing import Any

import torch

MAX_P = 32
MAX_N = 128
MAX_A = 16


class _MinimalNVRTCBackend:
    """Thin ctypes wrapper for PyTorch's `nvrtc64_*.dll` + `nvcuda.dll` with SHA-256 disk cache."""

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

        repo_root = Path(__file__).resolve().parents[2]
        self.default_cache_dir = repo_root / "data" / "genomic-agent-v3" / "nvrtc_cache"
        self.cache_hits = 0
        self.cache_misses = 0
        self.modules: dict[int, tuple[ctypes.c_void_p, ctypes.c_void_p]] = {}
        self.world_modules: dict[int, tuple[ctypes.c_void_p, ctypes.c_void_p]] = {}

    def _active_cache_dir(self) -> Path | None:
        if os.environ.get("AGI_NVRTC_DISABLE_CACHE", "").strip() == "1":
            return None
        env_cache = os.environ.get("AGI_NVRTC_CACHE_DIR", "").strip()
        if env_cache:
            return Path(env_cache)
        return self.default_cache_dir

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

    def _compile_and_load(
        self, dev_idx: int, src: bytes, unit_name: bytes, fn_name: bytes
    ) -> tuple[ctypes.c_void_p, ctypes.c_void_p]:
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

    def get_step_fn(self, device: torch.device) -> ctypes.c_void_p:
        dev_idx = 0 if device.index is None else int(device.index)
        if dev_idx not in self.modules:
            src = _MINIMAL_STEP_KERNEL_SRC.encode("ascii")
            mod, fn = self._compile_and_load(dev_idx, src, b"minimal_step_fused.cu", b"minimal_step_fused_kernel")
            self.modules[dev_idx] = (mod, fn)
        return self.modules[dev_idx][1]

    def get_world_step_fn(self, device: torch.device) -> ctypes.c_void_p:
        dev_idx = 0 if device.index is None else int(device.index)
        if dev_idx not in self.world_modules:
            src = _WORLD_STEP_KERNEL_SRC.encode("ascii")
            mod, fn = self._compile_and_load(
                dev_idx, src, b"mixed_revisit_world_step.cu", b"mixed_revisit_world_step_kernel"
            )
            self.world_modules[dev_idx] = (mod, fn)
        return self.world_modules[dev_idx][1]


_BACKEND: _MinimalNVRTCBackend | None = None


def get_minimal_nvrtc_backend() -> _MinimalNVRTCBackend:
    global _BACKEND
    if _BACKEND is None:
        _BACKEND = _MinimalNVRTCBackend()
    return _BACKEND


_MINIMAL_STEP_KERNEL_SRC = r"""
#define MAX_P 32
#define MAX_N 128
#define MAX_A 16

__device__ __forceinline__ float dev_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float dev_update_wd(
    float wd, float lr, float rho0, float dtanh, float dabs, float tr, float w_cap
) {
    float dec = fminf(0.99f, rho0 * dabs);
    return fminf(w_cap, fmaxf(-w_cap, (1.0f - dec) * wd + lr * dtanh * tr));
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

extern "C" __global__ void minimal_step_fused_kernel(
    int B,
    int P,
    int N,
    int A,
    int V,
    int t_step,
    int plastic,
    int use_gate,
    int use_elig,
    int use_ema,
    int use_syn_v,
    int single_w,
    int deterministic,
    int has_gumbel,
    int has_lesion,
    const float* __restrict__ x_t,
    const float* __restrict__ prev_reward,
    const float* __restrict__ gumbel_noise,
    const float* __restrict__ lesion_mask,
    float* __restrict__ h,
    float* __restrict__ h_ema,
    float* __restrict__ prev_hc,
    float* __restrict__ prev2_hc,
    float* __restrict__ prev_x,
    float* __restrict__ prev_a,
    float* __restrict__ prev2_a,
    float* __restrict__ prev_v,
    float* __restrict__ v_0,
    const float* __restrict__ W_init,
    float* __restrict__ W_d,
    float* __restrict__ E,
    const float* __restrict__ valid,
    const float* __restrict__ lr_mat,
    const float* __restrict__ z_i,
    const float* __restrict__ w_a0,
    const float* __restrict__ w_a1,
    const float* __restrict__ w_c0,
    const float* __restrict__ w_c1,
    const float* __restrict__ rho_0_arr,
    const float* __restrict__ gamma_arr,
    const float* __restrict__ v_lr_arr,
    const float* __restrict__ lam_arr,
    const float* __restrict__ ema_alpha_arr,
    const float* __restrict__ temp_arr,
    long long* __restrict__ out_action,
    float* __restrict__ out_logits,
    float* __restrict__ out_value
) {
    int b = (int)blockIdx.x;
    if (b >= B) {
        return;
    }
    int tid = (int)threadIdx.x;

    __shared__ float sh_x[MAX_P];
    __shared__ float sm_px[MAX_P];
    __shared__ float sm_phc[MAX_N];
    __shared__ float sm_p2hc[MAX_N];
    __shared__ float sh_hc_new[MAX_N];
    __shared__ float sm_pa[MAX_A];
    __shared__ float sm_p2a[MAX_A];
    __shared__ float sh_a_new[MAX_A];
    __shared__ float sh_scaled[MAX_A];
    __shared__ float sh_q_buf[MAX_A];
    __shared__ float sh_dtanh;
    __shared__ float sh_dabs;
    __shared__ float sh_v0_new;

    if (tid < P) {
        sh_x[tid] = x_t[b * P + tid];
        sm_px[tid] = prev_x[b * P + tid];
    }
    if (tid < A) {
        sm_pa[tid] = prev_a[b * A + tid];
        sm_p2a[tid] = prev2_a[b * A + tid];
    }
    for (int i = tid; i < N; i += blockDim.x) {
        sm_phc[i] = prev_hc[b * N + i];
        sm_p2hc[i] = prev2_hc[b * N + i];
    }
    __syncthreads();

    const float* W_init_b = W_init + (size_t)b * (size_t)V * (size_t)V;
    float* W_d_b = W_d + (size_t)b * (size_t)V * (size_t)V;
    float* E_b = (E != nullptr) ? (E + (size_t)b * (size_t)V * (size_t)V) : nullptr;
    const float* valid_b = valid + (size_t)b * (size_t)V * (size_t)V;
    const float* lr_mat_b = lr_mat + (size_t)b * (size_t)V * (size_t)V;

    float wa0 = w_a0[b];
    float wa1 = w_a1[b];
    float wc0 = (use_gate) ? w_c0[b] : 0.0f;
    float wc1 = (use_gate) ? w_c1[b] : 0.0f;
    float rho0 = rho_0_arr[b];
    float gamma_b = gamma_arr[b];
    float v_lr_b = v_lr_arr[b];
    float lam_b = (use_elig) ? lam_arr[b] : 0.0f;
    float ea = (use_ema) ? ema_alpha_arr[b] : 0.0f;
    float temp_b = temp_arr[b];

    // Stage 2: Internal node forward integration (S->I, I->I, M->I -> sensory gate -> state -> hc)
    for (int i = tid; i < N; i += blockDim.x) {
        int row = P + i;
        float vals_s[MAX_P];
        for (int s = 0; s < P; ++s) {
            int idx = row * V + s;
            float we = W_init_b[idx] + W_d_b[idx];
            vals_s[s] = we * sh_x[s];
        }
        float s_sum = sorted_sum(vals_s, P);

        float i_sum = 0.0f;
        for (int j = 0; j < N; ++j) {
            int idx = row * V + (P + j);
            float we = W_init_b[idx] + W_d_b[idx];
            i_sum += we * sm_phc[j];
        }

        float vals_m[MAX_A];
        for (int m = 0; m < A; ++m) {
            int idx = row * V + (P + N + m);
            float we = W_init_b[idx] + W_d_b[idx];
            vals_m[m] = we * sm_pa[m];
        }
        float m_sum = sorted_sum(vals_m, A);

        float u = (s_sum + i_sum) + m_sum;
        float z_val = z_i[b * N + i];
        float logit_g = wa0 + wa1 * z_val;
        if (use_gate) {
            logit_g += (wc0 + wc1 * z_val) * fabsf(s_sum);
        }
        float alpha_i = dev_sigmoid(logit_g);
        float lm = (has_lesion) ? lesion_mask[b * N + i] : 1.0f;
        float h_old = h[b * N + i];
        float h_new = ((1.0f - alpha_i) * h_old + alpha_i * tanhf(u)) * lm;
        h[b * N + i] = h_new;

        if (use_ema) {
            float he = (1.0f - ea) * h_ema[b * N + i] + ea * h_new;
            h_ema[b * N + i] = he;
            sh_hc_new[i] = (h_new - he) * lm;
        } else {
            h_ema[b * N + i] = 0.0f;
            sh_hc_new[i] = h_new;
        }
    }
    __syncthreads();

    // Stage 3: Pre-update pure synaptic self-value V_cur & bounded TD(0) modulation + v_0 update
    if (use_syn_v && t_step > 0 && plastic) {
        if (tid < A) {
            int m_row = P + N + tid;
            float acc = 0.0f;
            for (int i = 0; i < N; ++i) {
                int idx = m_row * V + (P + i);
                acc += (W_init_b[idx] + W_d_b[idx]) * sh_hc_new[i];
            }
            sh_q_buf[tid] = acc;
        }
    }
    __syncthreads();

    if (tid == 0) {
        float v0_cur = v_0[b];
        float dtanh = 0.0f;
        float dabs = 0.0f;
        float v0_next = v0_cur;
        if (t_step > 0 && plastic) {
            float v_rel = 0.0f;
            if (use_syn_v) {
                float sc_vals[MAX_A];
                float max_s = -1e30f;
                for (int m = 0; m < A; ++m) {
                    float s_v = sh_q_buf[m] / temp_b;
                    sc_vals[m] = s_v;
                    if (m == 0 || s_v > max_s) {
                        max_s = s_v;
                    }
                }
                float ex_vals[MAX_A];
                float ex_sort[MAX_A];
                for (int m = 0; m < A; ++m) {
                    float ev = expf(sc_vals[m] - max_s);
                    ex_vals[m] = ev;
                    ex_sort[m] = ev;
                }
                float sum_ex = sorted_sum(ex_sort, A);
                float pq_vals[MAX_A];
                for (int m = 0; m < A; ++m) {
                    pq_vals[m] = (ex_vals[m] / sum_ex) * (2.0f * tanhf(0.5f * sh_q_buf[m]));
                }
                v_rel = sorted_sum(pq_vals, A);
            }
            float v_cur = v_rel + v0_cur;
            float raw_delta = prev_reward[b] + gamma_b * v_cur - prev_v[b];
            float delta = fminf(3.0f, fmaxf(-3.0f, raw_delta));
            dtanh = tanhf(delta);
            dabs = fabsf(dtanh);
            v0_next = fminf(3.0f, fmaxf(-3.0f, v0_cur + v_lr_b * delta));
            v_0[b] = v0_next;
        }
        sh_dtanh = dtanh;
        sh_dabs = dabs;
        sh_v0_new = v0_next;
    }
    __syncthreads();

    // Stage 4: Strictly causal in-place plasticity update of W_d using end-of-(t-1) traces
    float w_cap = (single_w) ? 4.0f : 3.0f;
    if (t_step > 0 && plastic) {
        float dtanh = sh_dtanh;
        float dabs = sh_dabs;
        for (int i = tid; i < N; i += blockDim.x) {
            int row = P + i;
            float hc_prev = sm_phc[i];

            for (int s = 0; s < P; ++s) {
                int idx = row * V + s;
                if (valid_b[idx] > 0.0f) {
                    float tr = (use_elig) ? E_b[idx] : (hc_prev * sm_px[s]);
                    W_d_b[idx] = dev_update_wd(W_d_b[idx], lr_mat_b[idx], rho0, dtanh, dabs, tr, w_cap);
                }
            }
            for (int j = 0; j < N; ++j) {
                int idx = row * V + (P + j);
                if (valid_b[idx] > 0.0f) {
                    float tr = (use_elig) ? E_b[idx] : (hc_prev * sm_p2hc[j]);
                    W_d_b[idx] = dev_update_wd(W_d_b[idx], lr_mat_b[idx], rho0, dtanh, dabs, tr, w_cap);
                }
            }
            for (int m = 0; m < A; ++m) {
                int idx = row * V + (P + N + m);
                if (valid_b[idx] > 0.0f) {
                    float tr = (use_elig) ? E_b[idx] : (hc_prev * sm_p2a[m]);
                    W_d_b[idx] = dev_update_wd(W_d_b[idx], lr_mat_b[idx], rho0, dtanh, dabs, tr, w_cap);
                }
            }

            // M <- I parallelized along presynaptic neuron i
            for (int m = 0; m < A; ++m) {
                int idx_mi = (P + N + m) * V + (P + i);
                if (valid_b[idx_mi] > 0.0f) {
                    float tr = (use_elig) ? E_b[idx_mi] : (sm_pa[m] * hc_prev);
                    W_d_b[idx_mi] = dev_update_wd(W_d_b[idx_mi], lr_mat_b[idx_mi], rho0, dtanh, dabs, tr, w_cap);
                }
            }
        }
    }
    __syncthreads();

    // Stage 5: Motor readout (M <- I) and equivariant log-softmax + Gumbel selection + post-update V
    if (tid < A) {
        int m_row = P + N + tid;
        float acc = 0.0f;
        for (int i = 0; i < N; ++i) {
            int idx = m_row * V + (P + i);
            acc += (W_init_b[idx] + W_d_b[idx]) * sh_hc_new[i];
        }
        out_logits[b * A + tid] = acc;
        sh_q_buf[tid] = acc;
        sh_scaled[tid] = acc / temp_b;
    }
    __syncthreads();

    if (tid == 0) {
        float max_s = sh_scaled[0];
        for (int m = 1; m < A; ++m) {
            if (sh_scaled[m] > max_s) {
                max_s = sh_scaled[m];
            }
        }
        float exp_vals[MAX_A];
        float exp_sort[MAX_A];
        for (int m = 0; m < A; ++m) {
            float ev = expf(sh_scaled[m] - max_s);
            exp_vals[m] = ev;
            exp_sort[m] = ev;
        }
        float sum_exp = sorted_sum(exp_sort, A);
        float log_z = max_s + logf(sum_exp);

        float v_rel_after = 0.0f;
        if (use_syn_v) {
            float pq_vals[MAX_A];
            for (int m = 0; m < A; ++m) {
                pq_vals[m] = (exp_vals[m] / sum_exp) * (2.0f * tanhf(0.5f * sh_q_buf[m]));
            }
            v_rel_after = sorted_sum(pq_vals, A);
        }
        float v_after = v_rel_after + sh_v0_new;

        int best_m = 0;
        float best_score = (deterministic || !has_gumbel)
            ? sh_scaled[0]
            : ((sh_scaled[0] - log_z) + gumbel_noise[b * A + 0]);
        for (int m = 1; m < A; ++m) {
            float sc = (deterministic || !has_gumbel)
                ? sh_scaled[m]
                : ((sh_scaled[m] - log_z) + gumbel_noise[b * A + m]);
            if (sc > best_score) {
                best_score = sc;
                best_m = m;
            }
        }
        out_action[b] = (long long)best_m;
        out_value[b] = v_after;
        prev_v[b] = v_after;
        for (int m = 0; m < A; ++m) {
            sh_a_new[m] = (m == best_m) ? 1.0f : 0.0f;
        }
    }
    __syncthreads();

    // Stage 6: Update strictly causal convex eligibility trace E at END of tick t
    if (use_elig) {
        float one_minus_lam = 1.0f - lam_b;
        for (int i = tid; i < N; i += blockDim.x) {
            int row = P + i;
            float hc_i = sh_hc_new[i];

            for (int s = 0; s < P; ++s) {
                int idx = row * V + s;
                if (valid_b[idx] > 0.0f) {
                    E_b[idx] = lam_b * E_b[idx] + one_minus_lam * (hc_i * sh_x[s]);
                }
            }
            for (int j = 0; j < N; ++j) {
                int idx = row * V + (P + j);
                if (valid_b[idx] > 0.0f) {
                    E_b[idx] = lam_b * E_b[idx] + one_minus_lam * (hc_i * sm_phc[j]);
                }
            }
            for (int m = 0; m < A; ++m) {
                int idx = row * V + (P + N + m);
                if (valid_b[idx] > 0.0f) {
                    E_b[idx] = lam_b * E_b[idx] + one_minus_lam * (hc_i * sm_pa[m]);
                }
            }
            for (int m = 0; m < A; ++m) {
                int idx_mi = (P + N + m) * V + (P + i);
                if (valid_b[idx_mi] > 0.0f) {
                    E_b[idx_mi] = lam_b * E_b[idx_mi] + one_minus_lam * (sh_a_new[m] * hc_i);
                }
            }
        }
    }

    // Stage 7: Rotate causal history buffers
    if (tid < P) {
        prev_x[b * P + tid] = sh_x[tid];
    }
    if (tid < A) {
        prev2_a[b * A + tid] = sm_pa[tid];
        prev_a[b * A + tid] = sh_a_new[tid];
    }
    for (int i = tid; i < N; i += blockDim.x) {
        prev2_hc[b * N + i] = sm_phc[i];
        prev_hc[b * N + i] = sh_hc_new[i];
    }
}
"""


def minimal_nvrtc_step(
    *,
    b_size: int,
    port_dim: int,
    num_neurons: int,
    action_dim: int,
    t_step: int,
    plastic: bool,
    use_gate: bool,
    use_elig: bool,
    use_ema: bool,
    use_syn_v: bool = True,
    single_w: bool = False,
    deterministic: bool,
    x_t: torch.Tensor,
    prev_reward: torch.Tensor,
    gumbel_noise: torch.Tensor | None,
    lesion_mask: torch.Tensor | None,
    state_bufs: dict[str, torch.Tensor | None],
    param_bufs: dict[str, torch.Tensor],
    out_bufs: dict[str, torch.Tensor],
) -> None:
    """Launch the single-pass fused NVRTC CUDA kernel for one discrete graph tick."""
    if not deterministic and gumbel_noise is None:
        raise ValueError("gumbel_noise must be provided when deterministic=False")
    if port_dim <= 0 or port_dim > MAX_P:
        raise ValueError(f"port_dim={port_dim} must be in [1, {MAX_P}]")
    if num_neurons <= 0 or num_neurons > MAX_N:
        raise ValueError(f"num_neurons={num_neurons} must be in [1, {MAX_N}]")
    if action_dim <= 0 or action_dim > MAX_A:
        raise ValueError(f"action_dim={action_dim} must be in [1, {MAX_A}]")

    v_tot = port_dim + num_neurons + action_dim
    dev = x_t.device
    if dev.type != "cuda":
        raise ValueError(f"minimal_nvrtc_step requires a CUDA device, got {dev}")

    x_t = x_t.contiguous()
    prev_reward = prev_reward.contiguous()
    if gumbel_noise is not None:
        gumbel_noise = gumbel_noise.contiguous()
    if lesion_mask is not None:
        lesion_mask = lesion_mask.contiguous()
    for name, buf in state_bufs.items():
        if buf is not None and not buf.is_contiguous():
            raise ValueError(f"state_bufs[{name!r}] must be contiguous")
    for name, buf in param_bufs.items():
        if not buf.is_contiguous():
            raise ValueError(f"param_bufs[{name!r}] must be contiguous")
    for name, buf in out_bufs.items():
        if not buf.is_contiguous():
            raise ValueError(f"out_bufs[{name!r}] must be contiguous")

    backend = get_minimal_nvrtc_backend()
    fn = backend.get_step_fn(dev)

    def _ptr(t: torch.Tensor | None) -> ctypes.c_void_p:
        return ctypes.c_void_p(0 if t is None else int(t.data_ptr()))

    has_gumbel = 1 if (gumbel_noise is not None) else 0
    has_lesion = 1 if (lesion_mask is not None) else 0

    args = [
        ctypes.c_int(int(b_size)),
        ctypes.c_int(int(port_dim)),
        ctypes.c_int(int(num_neurons)),
        ctypes.c_int(int(action_dim)),
        ctypes.c_int(int(v_tot)),
        ctypes.c_int(int(t_step)),
        ctypes.c_int(1 if plastic else 0),
        ctypes.c_int(1 if use_gate else 0),
        ctypes.c_int(1 if use_elig else 0),
        ctypes.c_int(1 if use_ema else 0),
        ctypes.c_int(1 if use_syn_v else 0),
        ctypes.c_int(1 if single_w else 0),
        ctypes.c_int(1 if deterministic else 0),
        ctypes.c_int(has_gumbel),
        ctypes.c_int(has_lesion),
        _ptr(x_t),
        _ptr(prev_reward),
        _ptr(gumbel_noise),
        _ptr(lesion_mask),
        _ptr(state_bufs["h"]),
        _ptr(state_bufs["h_ema"]),
        _ptr(state_bufs["prev_hc"]),
        _ptr(state_bufs["prev2_hc"]),
        _ptr(state_bufs["prev_x"]),
        _ptr(state_bufs["prev_a"]),
        _ptr(state_bufs["prev2_a"]),
        _ptr(state_bufs["prev_v"]),
        _ptr(state_bufs["v_0"]),
        _ptr(param_bufs["W_init"]),
        _ptr(state_bufs["W_d"]),
        _ptr(state_bufs.get("E")),
        _ptr(param_bufs["valid"]),
        _ptr(param_bufs["lr_mat"]),
        _ptr(param_bufs["z_i"]),
        _ptr(param_bufs["w_a0"]),
        _ptr(param_bufs["w_a1"]),
        _ptr(param_bufs["w_c0"]),
        _ptr(param_bufs["w_c1"]),
        _ptr(param_bufs["rho_0"]),
        _ptr(param_bufs["gamma"]),
        _ptr(param_bufs["v_lr"]),
        _ptr(param_bufs["lam"]),
        _ptr(param_bufs["ema_alpha"]),
        _ptr(param_bufs["temp"]),
        _ptr(out_bufs["action"]),
        _ptr(out_bufs["logits"]),
        _ptr(out_bufs["value"]),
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
        raise RuntimeError(f"cuLaunchKernel(minimal_step_fused_kernel) failed: rc={rc}")


_WORLD_STEP_KERNEL_SRC = r"""
extern "C" __global__ void mixed_revisit_world_step_kernel(
    int B,
    int P,
    int A,
    int num_eras,
    int max_steps,
    int total_ticks,
    int t_next,
    int era,
    int next_era,
    float probe_reward,
    float premature_wait_penalty,
    float stall_ready_penalty,
    float hit_reward,
    float blind_miss_penalty,
    float clear_miss_penalty,
    float reward_offset,
    const long long* __restrict__ agent_action,
    const long long* __restrict__ action_perm,
    const long long* __restrict__ port_perm,
    const long long* __restrict__ swap_s_tbl,
    const long long* __restrict__ swap_p_tbl,
    const long long* __restrict__ rot_tbl,
    const long long* __restrict__ sign_tbl,
    const unsigned char* __restrict__ s_jump,
    const long long* __restrict__ s_rand,
    const long long* __restrict__ p_stream,
    const unsigned char* __restrict__ ambig_stream,
    const long long* __restrict__ delay_stream,
    const float* __restrict__ noise_stream,
    const float* __restrict__ dist_stream,
    long long* __restrict__ trial_idx,
    long long* __restrict__ stimulus,
    long long* __restrict__ polarity,
    unsigned char* __restrict__ ambiguous,
    unsigned char* __restrict__ probed,
    long long* __restrict__ phase,
    long long* __restrict__ wait_rem,
    float* __restrict__ out_obs,
    float* __restrict__ out_reward
) {
    int b = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (b >= B) {
        return;
    }

    long long act = agent_action[b];
    long long canon_act = action_perm[(size_t)b * (size_t)A + (size_t)act];

    long long stim = stimulus[b];
    long long pol = polarity[b];
    long long ss = swap_s_tbl[b * num_eras + era];
    long long sp = swap_p_tbl[b * num_eras + era];
    long long rot = rot_tbl[b * num_eras + era];
    long long sgn = sign_tbl[b * num_eras + era];
    long long echo_idx = (2 * (stim ^ ss) + (pol ^ sp) + rot) % 4;
    long long target_commit = (echo_idx + ((sgn > 0) ? 0 : 2)) % 4;

    long long cur_ti = trial_idx[b];
    long long max_tidx = (long long)(max_steps - 1);
    long long t_cur = (cur_ti < max_tidx) ? cur_ti : max_tidx;
    long long d_ticks = delay_stream[(size_t)b * (size_t)max_steps + (size_t)t_cur];
    int is_zero_d = (d_ticks == 0) ? 1 : 0;

    long long cur_phase = phase[b];
    int was_cue = (cur_phase == 0) ? 1 : 0;
    int was_echo = (cur_phase == 1) ? 1 : 0;
    int was_wait = (cur_phase == 2) ? 1 : 0;
    int was_ready = (cur_phase == 3) ? 1 : 0;
    int was_probed = (probed[b] != 0) ? 1 : 0;
    int was_ambig = (ambiguous[b] != 0) ? 1 : 0;

    int is_probe_act = (canon_act == 4) ? 1 : 0;
    int trigger_probe = (was_cue && is_probe_act) ? 1 : 0;
    int zero_commit_cue = (was_cue && is_zero_d && !is_probe_act) ? 1 : 0;
    int zero_commit_echo = (was_echo && is_zero_d) ? 1 : 0;
    int is_commit_tick = (was_ready || zero_commit_cue || zero_commit_echo) ? 1 : 0;

    int is_hit = (is_commit_tick && !is_probe_act && (canon_act == target_commit)) ? 1 : 0;
    int is_blind_miss = (is_commit_tick && !is_probe_act && !is_hit && was_ambig && !was_probed) ? 1 : 0;

    float commit_rew = is_probe_act
        ? stall_ready_penalty
        : (is_hit ? hit_reward : (is_blind_miss ? blind_miss_penalty : clear_miss_penalty));
    float wait_rew = is_probe_act ? 0.0f : premature_wait_penalty;
    float cue_rew = trigger_probe ? probe_reward : 0.0f;
    out_reward[b] = (is_commit_tick ? commit_rew : (was_wait ? wait_rew : cue_rew)) + reward_offset;

    int enter_wait = (!is_zero_d && ((was_cue && !is_probe_act) || was_echo)) ? 1 : 0;
    long long cur_wait_rem = wait_rem[b];
    int dec_wait = (was_wait && cur_wait_rem > 1) ? 1 : 0;
    int enter_ready = (was_wait && cur_wait_rem <= 1) ? 1 : 0;
    int advance_trial = is_commit_tick;

    long long next_phase = 0;
    if (trigger_probe) {
        next_phase = 1;
    }
    if (enter_wait || dec_wait) {
        next_phase = 2;
    }
    if (enter_ready) {
        next_phase = 3;
    }

    long long next_wait_rem = 0;
    if (enter_wait) {
        next_wait_rem = d_ticks;
    }
    if (dec_wait) {
        next_wait_rem = cur_wait_rem - 1;
    }

    int step_idx = (t_next < total_ticks) ? t_next : total_ticks;
    long long next_stim = stim;
    long long next_ti = cur_ti + (long long)advance_trial;
    long long next_pol = pol;
    unsigned char next_ambig = (unsigned char)was_ambig;
    if (advance_trial) {
        long long next_stim_det = (stim + 1) % 2;
        size_t s_off = (size_t)b * (size_t)max_steps + (size_t)step_idx;
        long long next_stim_rand = s_rand[s_off];
        next_stim = (s_jump[s_off] != 0) ? next_stim_rand : next_stim_det;
        long long t_idx = (next_ti < max_tidx) ? next_ti : max_tidx;
        size_t p_off = (size_t)b * (size_t)max_steps + (size_t)t_idx;
        next_pol = p_stream[p_off];
        next_ambig = ambig_stream[p_off];
    }
    unsigned char next_probed = advance_trial
        ? (unsigned char)0
        : (unsigned char)((was_probed || trigger_probe) ? 1 : 0);

    stimulus[b] = next_stim;
    trial_idx[b] = next_ti;
    polarity[b] = next_pol;
    ambiguous[b] = next_ambig;
    probed[b] = next_probed;
    phase[b] = next_phase;
    wait_rem[b] = next_wait_rem;

    // Render observation at new (t_next, next_era)
    int n_is_cue = (next_phase == 0) ? 1 : 0;
    int n_is_echo = (next_phase == 1) ? 1 : 0;
    int n_is_wait = (next_phase == 2) ? 1 : 0;
    int n_is_ready = (next_phase == 3) ? 1 : 0;
    int show_stim = (n_is_cue || n_is_echo) ? 1 : 0;

    long long t_cur2 = (next_ti < max_tidx) ? next_ti : max_tidx;
    long long d_trial2 = delay_stream[(size_t)b * (size_t)max_steps + (size_t)t_cur2];
    int is_zero_delay = (d_trial2 == 0) ? 1 : 0;
    int is_s1 = (next_stim == 1) ? 1 : 0;

    float canon[16];
    canon[0] = show_stim ? (is_s1 ? 0.0f : 1.0f) : 0.0f;
    canon[1] = show_stim ? (is_s1 ? 0.0f : 1.0f) : 0.0f;
    canon[2] = show_stim ? (is_s1 ? 1.0f : 0.0f) : 0.0f;
    canon[3] = show_stim ? (is_s1 ? 1.0f : 0.0f) : 0.0f;

    int revealed = (show_stim && ((next_ambig == 0) || (next_probed != 0))) ? 1 : 0;
    canon[4] = revealed ? ((next_pol == 0) ? 1.0f : 0.0f) : 0.5f;
    canon[5] = revealed ? ((next_pol == 1) ? 1.0f : 0.0f) : 0.5f;

    long long ss2 = swap_s_tbl[b * num_eras + next_era];
    long long sp2 = swap_p_tbl[b * num_eras + next_era];
    long long rot2 = rot_tbl[b * num_eras + next_era];
    long long sgn2 = sign_tbl[b * num_eras + next_era];
    long long echo_idx2 = (2 * (next_stim ^ ss2) + (next_pol ^ sp2) + rot2) % 4;
    float sgn2_f = (float)sgn2;
    canon[6] = (n_is_echo && echo_idx2 == 0) ? sgn2_f : 0.0f;
    canon[7] = (n_is_echo && echo_idx2 == 1) ? sgn2_f : 0.0f;
    canon[8] = (n_is_echo && echo_idx2 == 2) ? sgn2_f : 0.0f;
    canon[9] = (n_is_echo && echo_idx2 == 3) ? sgn2_f : 0.0f;

    canon[10] = n_is_cue ? 1.0f : (n_is_echo ? 0.7f : 0.0f);
    int commit_open_zero = ((n_is_cue || n_is_echo) && is_zero_delay) ? 1 : 0;
    canon[11] = (n_is_ready || commit_open_zero) ? 1.0f : (n_is_echo ? 0.7f : 0.0f);

    int use_dist = (n_is_wait || n_is_ready) ? 1 : 0;
    size_t n_base = ((size_t)b * (size_t)max_steps + (size_t)t_next) * (size_t)P;
    for (int p = 0; p < P; ++p) {
        float add_val = use_dist
            ? ((p >= 10) ? 0.0f : dist_stream[n_base + (size_t)p])
            : noise_stream[n_base + (size_t)p];
        canon[p] += add_val;
    }

    for (int p = 0; p < P; ++p) {
        long long src_p = port_perm[(size_t)b * (size_t)P + (size_t)p];
        out_obs[(size_t)b * (size_t)P + (size_t)p] = canon[(int)src_p];
    }
}
"""


def minimal_nvrtc_world_step(
    world: Any,
    agent_action: torch.Tensor,
    out_obs: torch.Tensor,
    out_reward: torch.Tensor,
) -> None:
    """Bit-exact fused NVRTC launch for one tick of `MixedHorizonRevisitWorld` on CUDA."""
    dev = out_obs.device
    if dev.type != "cuda":
        raise ValueError(f"minimal_nvrtc_world_step requires a CUDA device, got {dev}")
    if int(world.port_dim) != 12:
        raise ValueError(f"minimal_nvrtc_world_step requires port_dim == 12, got {world.port_dim}")
    if world._dist_stream is None:
        raise ValueError("minimal_nvrtc_world_step requires world._dist_stream to be present")

    b_size = int(world.batch_size)
    p_dim = int(world.port_dim)
    a_dim = int(world.action_dim)
    num_eras = int(world._swap_s_tbl.shape[1])
    max_steps = int(world._delay_stream.shape[1])
    t_next = int(world.t) + 1
    era = int(world.current_era(world.t))
    next_era = int(world.current_era(t_next))

    act = agent_action.to(device=dev, dtype=torch.long).contiguous()
    if not out_obs.is_contiguous() or not out_reward.is_contiguous():
        raise ValueError("out_obs and out_reward must be contiguous")

    cfg = world.config
    backend = get_minimal_nvrtc_backend()
    fn = backend.get_world_step_fn(dev)

    def _ptr(t: torch.Tensor) -> ctypes.c_void_p:
        return ctypes.c_void_p(int(t.data_ptr()))

    args = [
        ctypes.c_int(b_size),
        ctypes.c_int(p_dim),
        ctypes.c_int(a_dim),
        ctypes.c_int(num_eras),
        ctypes.c_int(max_steps),
        ctypes.c_int(int(world.total_ticks)),
        ctypes.c_int(t_next),
        ctypes.c_int(era),
        ctypes.c_int(next_era),
        ctypes.c_float(float(cfg.probe_reward)),
        ctypes.c_float(float(cfg.premature_wait_penalty)),
        ctypes.c_float(float(cfg.stall_ready_penalty)),
        ctypes.c_float(float(cfg.hit_reward)),
        ctypes.c_float(float(cfg.blind_miss_penalty)),
        ctypes.c_float(float(cfg.clear_miss_penalty)),
        ctypes.c_float(float(cfg.reward_offset)),
        _ptr(act),
        _ptr(world.action_perm),
        _ptr(world.port_perm),
        _ptr(world._swap_s_tbl),
        _ptr(world._swap_p_tbl),
        _ptr(world._rot_tbl),
        _ptr(world._sign_tbl),
        _ptr(world._s_jump),
        _ptr(world._s_rand),
        _ptr(world._p_stream),
        _ptr(world._ambig_stream),
        _ptr(world._delay_stream),
        _ptr(world._noise_stream),
        _ptr(world._dist_stream),
        _ptr(world.trial_idx),
        _ptr(world.stimulus),
        _ptr(world.polarity),
        _ptr(world.ambiguous),
        _ptr(world.probed),
        _ptr(world.phase),
        _ptr(world.wait_rem),
        _ptr(out_obs),
        _ptr(out_reward),
    ]
    arg_ptrs = (ctypes.c_void_p * len(args))(*[ctypes.cast(ctypes.byref(a), ctypes.c_void_p) for a in args])
    stream_ptr = ctypes.c_void_p(int(torch.cuda.current_stream(dev).cuda_stream))
    grid_x = (b_size + 127) // 128
    rc = backend.nvcuda.cuLaunchKernel(
        fn,
        grid_x, 1, 1,
        128, 1, 1,
        0,
        stream_ptr,
        arg_ptrs,
        None,
    )
    if rc != 0:
        raise RuntimeError(f"cuLaunchKernel(mixed_revisit_world_step_kernel) failed: rc={rc}")
    world.t = t_next
