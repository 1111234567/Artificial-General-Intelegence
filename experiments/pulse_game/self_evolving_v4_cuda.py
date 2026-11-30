"""Compatibility re-export facade for Wave B1 NVRTC kernels (`cuda_kernels/v4_runners.py`)."""

from __future__ import annotations

from .cuda_kernels.nvrtc_runtime import (  # noqa: F401
    V4_CUDA_BLOCK_SUM4_VALS,
    V4_CUDA_BLOCK_SUM_64,
    V4FusedRunnerBase,
    _get_nvrtc_backend,
    _launch,
    check_nvrtc_available,
    get_cached_nvrtc_functions,
)
from .cuda_kernels.v4_runners import (  # noqa: F401
    FusedV4ContinuousRunner,
    _V4_MODULES,
    _get_v4_functions,
    _v4_continuous_kernel_source,
    cuda_v4_continuous_available,
)
from .v4_core import (  # noqa: F401
    V4_ACTION_DIM,
    V4_BLOCK_SIZE,
    V4_D_CROSS,
    V4_H_DIM,
    V4_N_BLOCKS,
    V4_P_EXT,
    V4_PORTS,
)
