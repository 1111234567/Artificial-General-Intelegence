"""Shared zero-dependency NVRTC compilation runtime, cache, and V4/V5 runner primitives."""

from __future__ import annotations

from collections.abc import Callable
import ctypes
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import tempfile
from typing import Any

import torch

from ..v4_core import V4_ACTION_DIM, V4_BLOCK_SIZE, V4_D_CROSS, V4_H_DIM, V4_N_BLOCKS, V4_PORTS

EPS = 1e-4


ETA_MAX = 4.0


LOGIT_CAP = 6.0


PORTS = 10


_PHILOX_HEADER = r"""
__device__ __forceinline__ uint4 philox4x32_10(uint4 ctr, unsigned int k0, unsigned int k1) {
    const unsigned int M0 = 0xD2511F53u;
    const unsigned int M1 = 0xCD9E8D57u;
    const unsigned int W0 = 0x9E3779B9u;
    const unsigned int W1 = 0xBB67AE85u;
    #pragma unroll
    for (int r = 0; r < 10; ++r) {
        unsigned int hi0 = __umulhi(M0, ctr.x);
        unsigned int lo0 = M0 * ctr.x;
        unsigned int hi1 = __umulhi(M1, ctr.z);
        unsigned int lo1 = M1 * ctr.z;
        ctr = make_uint4(hi1 ^ ctr.y ^ k0, lo1, hi0 ^ ctr.w ^ k1, lo0);
        k0 += W0;
        k1 += W1;
    }
    return ctr;
}

__device__ __forceinline__ float u32_to_u01(unsigned int x) {
    return (float)(x >> 8) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ float2 u32pair_to_norm2(unsigned int a, unsigned int b) {
    float u1 = ((float)(a >> 8) + 0.5f) * (1.0f / 16777216.0f);
    float u2 = ((float)(b >> 8) * (1.0f / 16777216.0f)) * 6.283185307179586f;
    float r = sqrtf(-2.0f * logf(u1));
    float s, c;
    sincosf(u2, &s, &c);
    return make_float2(r * c, r * s);
}

__device__ __forceinline__ float philox_normal_at(
    unsigned int seed, unsigned int step, unsigned int tag, unsigned int idx
) {
    uint4 ctr = make_uint4(idx >> 1, tag, step, 0xA5A55A5Au);
    uint4 out = philox4x32_10(ctr, seed, seed ^ 0x9E3779B9u);
    float2 z = u32pair_to_norm2(out.x, out.y);
    return (idx & 1u) ? z.y : z.x;
}

__device__ __forceinline__ float philox_uniform_at(
    unsigned int seed, unsigned int step, unsigned int tag, unsigned int idx
) {
    uint4 ctr = make_uint4(idx >> 2, tag, step, 0x3C6EF372u);
    uint4 out = philox4x32_10(ctr, seed, seed ^ 0xBB67AE85u);
    unsigned int lane = idx & 3u;
    unsigned int v = (lane == 0u) ? out.x : ((lane == 1u) ? out.y : ((lane == 2u) ? out.z : out.w));
    return u32_to_u01(v);
}

__device__ __forceinline__ float dev_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float dev_softplus(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}
"""


class _NVRTCBackend:
    """Thin ctypes bindings to PyTorch's `nvrtc64_*.dll` and driver `nvcuda.dll`."""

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
        self.nvrtc.nvrtcCompileProgram.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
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
        self.nvcuda.cuFuncGetAttribute.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_void_p]
        self.nvcuda.cuFuncGetAttribute.restype = ctypes.c_int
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

        self.rollout_modules: dict[
            tuple[int, int, int, int, int, int, int, int],
            tuple[ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p],
        ] = {}
        self.evo_modules: dict[tuple[int, int, int, int], tuple[ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]] = {}
        self.nes_modules: dict[tuple[int, int, int, int, int], tuple[ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]] = {}
        self.multi_action_modules: dict[
            tuple[int, int, int, int, int, int, int, int, int, int],
            tuple[ctypes.c_void_p, ctypes.c_void_p],
        ] = {}
        self.active_inquiry_modules: dict[tuple[int, int, int, int, int], tuple[ctypes.c_void_p, ctypes.c_void_p]] = {}
        self.modular_modules: dict[tuple[int, int, int, int, int, int, int], tuple[ctypes.c_void_p, ctypes.c_void_p]] = {}
        self.dense_me_modules: dict[tuple[int, int, int, int, int, int], tuple[ctypes.c_void_p, ctypes.c_void_p]] = {}
        self.noisy_tv_modules: dict[tuple[int, int, int, int, int, int, int], tuple[ctypes.c_void_p, ctypes.c_void_p]] = {}
        self.sequence_modules: dict[tuple[int, int, int, int, int, int, int, int], tuple[ctypes.c_void_p, ctypes.c_void_p]] = {}
        self.online_modules: dict[tuple[int, int, int, int], tuple[ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]] = {}

    def _active_cache_dir(self) -> Path | None:
        if os.environ.get("AGI_NVRTC_DISABLE_CACHE", "").strip() == "1":
            return None
        env_cache = os.environ.get("AGI_NVRTC_CACHE_DIR", "").strip()
        if env_cache:
            return Path(env_cache)
        return self.cache_dir

    def _load_image_and_functions(self, raw_bytes: bytes, fn_names: tuple[bytes, ...]):
        buf = ctypes.create_string_buffer(raw_bytes, len(raw_bytes))
        mod = ctypes.c_void_p()
        rc_mod = self.nvcuda.cuModuleLoadData(ctypes.byref(mod), ctypes.cast(buf, ctypes.c_void_p))
        if rc_mod != 0:
            raise RuntimeError(f"cuModuleLoadData failed: rc={rc_mod}")
        fns = []
        for fname in fn_names:
            fn = ctypes.c_void_p()
            if self.nvcuda.cuModuleGetFunction(ctypes.byref(fn), mod, fname) != 0:
                raise RuntimeError(f"cuModuleGetFunction({fname!r}) failed")
            fns.append(fn)
        return mod, *fns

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

    def _compile_and_load(self, dev_idx: int, src: bytes, unit_name: bytes, fn_names: tuple[bytes, ...]):
        with torch.cuda.device(dev_idx):
            torch.empty(1, device=torch.device("cuda", dev_idx))
            props = torch.cuda.get_device_properties(dev_idx)
            sm_tag = f"sm_{props.major}{props.minor}"
            cuda_ver = str(torch.version.cuda or "unknown")
            cache_dir = self._active_cache_dir()
            cache_key = None
            if cache_dir is not None:
                h = hashlib.sha256(f"{self.nvrtc_name}|{cuda_ver}|{sm_tag}|".encode("ascii") + src).hexdigest()[:32]
                cache_key = h
                for ext in (".cubin", ".ptx"):
                    cpath = cache_dir / f"{cache_key}{ext}"
                    if cpath.is_file():
                        try:
                            raw_cached = cpath.read_bytes()
                            if raw_cached:
                                loaded = self._load_image_and_functions(raw_cached, fn_names)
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

            loaded = self._load_image_and_functions(raw_bytes, fn_names)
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

    def get_functions(
        self,
        device: torch.device,
        n_dim: int,
        key_is_relu: int = 1,
        plastic: int = 1,
        dopamine_gated: int = 1,
        with_dual: int = 0,
        efference_dim: int = 2,
        efference_mode: int = 0,
    ):
        dev_idx = 0 if device.index is None else int(device.index)
        key = (
            dev_idx,
            int(n_dim),
            int(key_is_relu),
            int(plastic),
            int(dopamine_gated),
            int(with_dual),
            int(efference_dim),
            int(efference_mode),
        )
        cached = self.rollout_modules.get(key)
        if cached is not None:
            return cached
        from .v1_v2_runners import _rollout_kernel_source

        src = _rollout_kernel_source(n_dim, key_is_relu, plastic, dopamine_gated, with_dual, efference_dim, efference_mode)
        res = self._compile_and_load(
            dev_idx, src, b"self_evolving_rollouts.cu", (b"fused_two_site_rollout", b"fused_multi_era_rollout")
        )
        self.rollout_modules[key] = res
        return res

    def get_evo_functions(self, device: torch.device, max_n: int, plastic: int, dopamine_gated: int):
        dev_idx = 0 if device.index is None else int(device.index)
        key = (dev_idx, int(max_n), int(plastic), int(dopamine_gated))
        cached = self.evo_modules.get(key)
        if cached is not None:
            return cached
        from .v1_v2_runners import _evo_and_nes_kernel_source

        src = _evo_and_nes_kernel_source(max_n, plastic, dopamine_gated)
        res = self._compile_and_load(
            dev_idx,
            src,
            b"self_evolving_evo.cu",
            (b"sample_multi_era_episodes_kernel", b"lineage_spawn_and_cache_kernel", b"lineage_select_and_update_kernel"),
        )
        self.evo_modules[key] = res
        return res

    def get_nes_functions(self, device: torch.device, width: int, plastic: int, dopamine_gated: int, ports_dim: int = PORTS):
        dev_idx = 0 if device.index is None else int(device.index)
        key = (dev_idx, int(width), int(plastic), int(dopamine_gated), int(ports_dim))
        cached = self.nes_modules.get(key)
        if cached is not None:
            return cached
        from .v1_v2_runners import _nes_kernel_source

        src = _nes_kernel_source(width, plastic, dopamine_gated, ports_dim=ports_dim)
        res = self._compile_and_load(
            dev_idx,
            src,
            b"self_evolving_nes.cu",
            (b"nes_scatter_and_cache_kernel", b"nes_rank_adam_step_kernel"),
        )
        self.nes_modules[key] = res
        return res

    def get_multi_action_function(
        self,
        device: torch.device,
        n_dim: int,
        ports_dim: int,
        action_dim: int,
        key_is_relu: int = 1,
        plastic: int = 1,
        dopamine_gated: int = 1,
        continuous_mode: int = 0,
        with_probe: int = 0,
        efference_rule: int = 0,
    ):
        dev_idx = 0 if device.index is None else int(device.index)
        key = (
            dev_idx,
            int(n_dim),
            int(ports_dim),
            int(action_dim),
            int(key_is_relu),
            int(plastic),
            int(dopamine_gated),
            int(continuous_mode),
            int(with_probe),
            int(efference_rule),
        )
        cached = self.multi_action_modules.get(key)
        if cached is not None:
            return cached
        from .v1_v2_runners import _multi_action_kernel_source

        src = _multi_action_kernel_source(
            n_dim, ports_dim, action_dim, key_is_relu, plastic, dopamine_gated, continuous_mode, with_probe, efference_rule
        )
        res = self._compile_and_load(dev_idx, src, b"self_evolving_multi_action.cu", (b"fused_multi_action_rollout",))
        self.multi_action_modules[key] = res
        return res

    def get_active_inquiry_function(
        self,
        device: torch.device,
        n_dim: int,
        key_is_relu: int = 1,
        plastic: int = 1,
        dopamine_gated: int = 1,
    ):
        dev_idx = 0 if device.index is None else int(device.index)
        key = (dev_idx, int(n_dim), int(key_is_relu), int(plastic), int(dopamine_gated))
        cached = self.active_inquiry_modules.get(key)
        if cached is not None:
            return cached
        from .v1_v2_runners import _active_inquiry_kernel_source

        src = _active_inquiry_kernel_source(n_dim, key_is_relu, plastic, dopamine_gated)
        res = self._compile_and_load(
            dev_idx, src, b"self_evolving_active_inquiry.cu", (b"fused_active_inquiry_rollout",)
        )
        self.active_inquiry_modules[key] = res
        return res

    def get_modular_function(
        self,
        device: torch.device,
        n_blocks: int,
        ports_dim: int = 24,
        d_cross: int = 8,
        key_is_relu: int = 1,
        plastic: int = 1,
        dopamine_gated: int = 1,
    ):
        dev_idx = 0 if device.index is None else int(device.index)
        key = (
            dev_idx,
            int(n_blocks),
            int(ports_dim),
            int(d_cross),
            int(key_is_relu),
            int(plastic),
            int(dopamine_gated),
        )
        cached = self.modular_modules.get(key)
        if cached is not None:
            return cached
        from .v3_modular_runners import _modular_multi_era_kernel_source

        src = _modular_multi_era_kernel_source(n_blocks, ports_dim, d_cross, key_is_relu, plastic, dopamine_gated)
        res = self._compile_and_load(
            dev_idx, src, b"self_evolving_modular.cu", (b"fused_modular_multi_era_rollout",)
        )
        self.modular_modules[key] = res
        return res

    def get_dense_multi_era_function(
        self,
        device: torch.device,
        n_dim: int,
        ports_dim: int = 24,
        key_is_relu: int = 1,
        plastic: int = 1,
        dopamine_gated: int = 1,
    ):
        dev_idx = 0 if device.index is None else int(device.index)
        key = (dev_idx, int(n_dim), int(ports_dim), int(key_is_relu), int(plastic), int(dopamine_gated))
        cached = self.dense_me_modules.get(key)
        if cached is not None:
            return cached
        from .v3_modular_runners import _dense_multi_era_kernel_source

        src = _dense_multi_era_kernel_source(n_dim, ports_dim, key_is_relu, plastic, dopamine_gated)
        res = self._compile_and_load(
            dev_idx, src, b"self_evolving_dense_me.cu", (b"fused_dense_multi_era_rollout",)
        )
        self.dense_me_modules[key] = res
        return res

    def get_noisy_tv_function(
        self,
        device: torch.device,
        n_dim: int = 16,
        ports_dim: int = 16,
        action_dim: int = 4,
        key_is_relu: int = 1,
        plastic: int = 1,
        dopamine_gated: int = 1,
    ):
        dev_idx = 0 if device.index is None else int(device.index)
        key = (
            dev_idx,
            int(n_dim),
            int(ports_dim),
            int(action_dim),
            int(key_is_relu),
            int(plastic),
            int(dopamine_gated),
        )
        cached = self.noisy_tv_modules.get(key)
        if cached is not None:
            return cached
        from .v3_pillars_runners import _noisy_tv_inquiry_kernel_source

        src = _noisy_tv_inquiry_kernel_source(
            n_dim, ports_dim, action_dim, key_is_relu, plastic, dopamine_gated
        )
        res = self._compile_and_load(
            dev_idx, src, b"self_evolving_noisy_tv.cu", (b"fused_noisy_tv_inquiry_rollout",)
        )
        self.noisy_tv_modules[key] = res
        return res

    def get_sequence_function(
        self,
        device: torch.device,
        n_dim: int = 16,
        ports_dim: int = 16,
        action_dim: int = 2,
        horizon: int = 3,
        key_is_relu: int = 1,
        plastic: int = 1,
        dopamine_gated: int = 1,
        multi_step_trace: int = 1,
    ):
        dev_idx = 0 if device.index is None else int(device.index)
        key = (
            dev_idx,
            int(n_dim),
            int(ports_dim),
            int(action_dim),
            int(horizon),
            int(key_is_relu),
            int(plastic),
            int(dopamine_gated),
            int(multi_step_trace),
        )
        cached = self.sequence_modules.get(key)
        if cached is not None:
            return cached
        from .v3_pillars_runners import _sequence_trace_kernel_source

        src = _sequence_trace_kernel_source(
            n_dim, ports_dim, action_dim, horizon, key_is_relu, plastic, dopamine_gated, multi_step_trace
        )
        res = self._compile_and_load(
            dev_idx, src, b"self_evolving_sequence.cu", (b"fused_sequence_trace_rollout",)
        )
        self.sequence_modules[key] = res
        return res

    def get_online_functions(
        self,
        device: torch.device,
        h_dim: int = 30,
        ports_dim: int = 16,
        action_dim: int = 2,
    ):
        dev_idx = 0 if device.index is None else int(device.index)
        key = (dev_idx, int(h_dim), int(ports_dim), int(action_dim))
        cached = self.online_modules.get(key)
        if cached is not None:
            return cached
        from .v3_pillars_runners import _online_single_life_kernel_source

        src = _online_single_life_kernel_source(h_dim, ports_dim, action_dim)
        res = self._compile_and_load(
            dev_idx, src, b"self_evolving_online.cu", (b"fused_online_block_train", b"fused_online_eval_batch")
        )
        self.online_modules[key] = res
        return res

    def kernel_attributes(self, fn: ctypes.c_void_p) -> dict[str, int]:
        attrs = {}
        for name, attr_id in (("max_threads", 0), ("shared_bytes", 1), ("local_spill_bytes", 3), ("num_regs", 4)):
            v = ctypes.c_int()
            self.nvcuda.cuFuncGetAttribute(ctypes.byref(v), attr_id, fn)
            attrs[name] = int(v.value)
        return attrs


def _get_nvrtc_backend() -> _NVRTCBackend:
    return _NVRTCBackend()


def cuda_fused_available(device: torch.device | str | None = None, width: int = 16) -> bool:
    """Return True if CUDA NVRTC fused kernels can be compiled and launched on `device`."""
    if not torch.cuda.is_available() or int(width) > 32 or int(width) < 2:
        return False
    dev = torch.device("cuda" if device is None else device)
    if dev.type != "cuda":
        return False
    try:
        _get_nvrtc_backend().get_functions(dev, int(width), 1, 1, 1, 0, 2)
        return True
    except Exception:
        return False


def _launch(
    backend: _NVRTCBackend,
    fn: ctypes.c_void_p,
    grid: tuple[int, int, int],
    block: tuple[int, int, int],
    c_args: list,
    device: torch.device,
) -> None:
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


V4_CUDA_BLOCK_SUM_64 = r"""__device__ __forceinline__ float block_sum_64(float v, float* s_warp) {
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
}"""

V4_CUDA_BLOCK_SUM4_VALS = r"""__device__ __forceinline__ void block_sum4_vals(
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
}"""


def get_cached_nvrtc_functions(
    cache_dict: dict[Any, Any],
    key: Any,
    device: torch.device,
    src_fn: Callable[[], bytes],
    unit_name: bytes,
    fn_names: tuple[bytes, ...],
):
    """Compile and cache NVRTC module functions per device and geometry key."""
    cached = cache_dict.get(key)
    if cached is not None:
        return cached
    res = _get_nvrtc_backend()._compile_and_load(0 if device.index is None else int(device.index), src_fn(), unit_name, fn_names)
    cache_dict[key] = res
    return res


def check_nvrtc_available(device: torch.device | str | None, getter_fn: Callable[[torch.device], Any]) -> bool:
    """Return True if CUDA NVRTC kernels loaded via `getter_fn` compile cleanly on `device`."""
    if not torch.cuda.is_available():
        return False
    dev = torch.device("cuda" if device is None else device)
    if dev.type != "cuda":
        return False
    try:
        getter_fn(dev)
        return True
    except Exception:
        return False


def _cptr(
    tensor: torch.Tensor | None, refs: list[Any], *, dtype: torch.dtype | None = None
) -> ctypes.c_uint64:
    """Return ctypes pointer for `tensor` (0 if None), keeping contiguous copy alive in `refs`."""
    if tensor is None:
        return ctypes.c_uint64(0)
    c = (tensor.to(dtype=dtype) if (dtype is not None and tensor.dtype != dtype) else tensor).contiguous()
    refs.append(c)
    return ctypes.c_uint64(c.data_ptr())


class V4FusedRunnerBase:
    """Shared base allocating NVRTC handles and common V4/V5 gradient/covariance buffers."""

    def __init__(self, device: torch.device | str, getter_fn: Callable[[torch.device], Any]) -> None:
        self.device = torch.device(device)
        self.backend = _get_nvrtc_backend()
        _, self.fn_train, self.fn_eval = getter_fn(self.device)
        dev = self.device
        self.out_g_wloc = torch.zeros((V4_N_BLOCKS, V4_BLOCK_SIZE, V4_BLOCK_SIZE), device=dev, dtype=torch.float32)
        self.out_g_wcross = torch.zeros((V4_H_DIM, V4_D_CROSS), device=dev, dtype=torch.float32)
        self.out_g_uh = torch.zeros((V4_H_DIM, V4_PORTS), device=dev, dtype=torch.float32)
        self.out_g_bh = torch.zeros((V4_H_DIM,), device=dev, dtype=torch.float32)
        self.out_g_wah = torch.zeros((V4_ACTION_DIM, V4_H_DIM), device=dev, dtype=torch.float32)
        self.out_g_ba = torch.zeros((V4_ACTION_DIM,), device=dev, dtype=torch.float32)
        self.out_cov_x = torch.zeros((V4_PORTS, V4_PORTS), device=dev, dtype=torch.float32)
        self.out_cov_h = torch.zeros((V4_H_DIM + 1, V4_H_DIM + 1), device=dev, dtype=torch.float32)
        self.eval_cap_l = 0
        self.eval_cap_kn0 = 0
        self.ev_kn0: torch.Tensor | None = None

    def _init_eval_life_buffers(self, cap_l: int, names: tuple[str, ...]) -> None:
        self.eval_cap_l = int(cap_l)
        for name in names:
            setattr(self, name, torch.zeros((self.eval_cap_l,), device=self.device, dtype=torch.float32))

    def _ensure_eval_life_buffers(self, lives: int, names: tuple[str, ...]) -> None:
        if lives > self.eval_cap_l:
            self._init_eval_life_buffers(lives, names)
        for name in names:
            getattr(self, name)[:lives].zero_()

    def _ensure_eval_kn0(self, rows: int) -> None:
        if rows > self.eval_cap_kn0 or self.ev_kn0 is None:
            self.eval_cap_kn0 = int(rows)
            self.ev_kn0 = torch.zeros((self.eval_cap_kn0, V4_H_DIM), device=self.device, dtype=torch.float32)
        self.ev_kn0[:rows].zero_()

    def _pack_base_params(
        self,
        params: dict[str, torch.Tensor],
        port_perm: torch.Tensor | None = None,
        action_perm: torch.Tensor | None = None,
    ) -> tuple[list[ctypes.c_uint64], list[ctypes.c_uint64], tuple[torch.Tensor | None, ...]]:
        """Contiguous-pack base organism tensors and optional permutations, returning args and keepalive refs."""
        dev = self.device
        tensors = (
            params["W_loc"].contiguous(),
            params["W_cross"].contiguous(),
            params["idx_cross"].to(dtype=torch.long).contiguous(),
            params["U_h"].contiguous(),
            params["b_h"].contiguous(),
            params["W_ah"].contiguous(),
            params["b_a"].contiguous(),
            params["tau_h"].contiguous(),
        )
        perm_p = port_perm.to(device=dev, dtype=torch.int32).contiguous() if port_perm is not None else None
        perm_a = action_perm.to(device=dev, dtype=torch.int32).contiguous() if action_perm is not None else None
        param_ptrs = [ctypes.c_uint64(t.data_ptr()) for t in tensors]
        perm_ptrs = [
            ctypes.c_uint64(perm_p.data_ptr() if perm_p is not None else 0),
            ctypes.c_uint64(perm_a.data_ptr() if perm_a is not None else 0),
        ]
        return param_ptrs, perm_ptrs, (*tensors, perm_p, perm_a)

    def _base_grad_ptrs(self, extra_after_bh: tuple[torch.Tensor, ...] = ()) -> list[ctypes.c_uint64]:
        tensors: list[torch.Tensor] = [
            self.out_g_wloc,
            self.out_g_wcross,
            self.out_g_uh,
            self.out_g_bh,
            *extra_after_bh,
            self.out_g_wah,
            self.out_g_ba,
            self.out_cov_x,
            self.out_cov_h,
        ]
        return [ctypes.c_uint64(t.data_ptr()) for t in tensors]

    def _base_grad_outputs(self, *, clone: bool = False) -> dict[str, torch.Tensor]:
        raw = {
            "g_W_loc": self.out_g_wloc,
            "g_W_cross": self.out_g_wcross,
            "g_U_h": self.out_g_uh,
            "g_b_h": self.out_g_bh,
            "g_W_ah": self.out_g_wah,
            "g_b_a": self.out_g_ba,
            "cov_x": self.out_cov_x,
            "cov_h": self.out_cov_h,
        }
        return {k: v.clone() for k, v in raw.items()} if clone else raw

    def _compute_eval_cos_kn(
        self, start_k: int, end_k: int, ctx_slice: torch.Tensor | None = None
    ) -> float:
        if end_k - start_k < 2 or self.ev_kn0 is None:
            return 0.0
        kstack = self.ev_kn0[start_k:end_k]
        sims = (kstack @ kstack.transpose(0, 1)).clamp(-1.0, 1.0)
        if ctx_slice is not None:
            c0 = ctx_slice.reshape(-1).to(device=self.device)
            diff_mask = c0.unsqueeze(1) != c0.unsqueeze(0)
            mask = (
                diff_mask.to(torch.float32)
                if bool(diff_mask.any().item())
                else (1.0 - torch.eye(kstack.shape[0], device=self.device))
            )
        else:
            mask = 1.0 - torch.eye(kstack.shape[0], device=self.device)
        return float((sims.abs() * mask).sum().item() / mask.sum().clamp_min(1.0).item())

    def kernel_attributes(self) -> dict[str, dict[str, int]]:
        """Inspect compiled kernel registers, shared memory, and `local_spill_bytes`."""
        return {
            "train": self.backend.kernel_attributes(self.fn_train),
            "eval": self.backend.kernel_attributes(self.fn_eval),
        }
