"""Compatibility re-export facade for Pillar V5-1 NVRTC kernels (`cuda_kernels/v5_runners.py`)."""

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
from .cuda_kernels.v5_runners import (  # noqa: F401
    FusedV5SleepRunner,
    _V5_P1_MODULES,
    _get_v5_p1_functions,
    _v5_sleep_kernel_source,
    cuda_v5_sleep_available,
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
