from __future__ import annotations

from typing import Any, Sequence

from .gpu_runtime import GPUResidentRuntimeError


class GPUCollectiveError(GPUResidentRuntimeError):
    pass


def all_reduce_sum_inplace(arrays: Sequence[Any], *, nccl_enabled: bool = True) -> None:
    """Sum full-volume gradients across devices without host staging.

    Single-GPU runs need no collective. Multi-GPU NCCL setup is deliberately
    strict here: a production resident run must not silently reduce full
    gradients through CPU memory.
    """
    if len(arrays) <= 1:
        return
    if not nccl_enabled:
        raise GPUCollectiveError(
            "Multi-GPU resident PDHG requires GPU-side all-reduce. NCCL is disabled, and host-side "
            "full-gradient reduction is not allowed for true resident mode."
        )
    raise GPUCollectiveError(
        "Multi-GPU NCCL all-reduce plumbing is not initialized in this build. Use a single GPU for the "
        "resident core milestone, or add CuPy NCCL communicator setup before enabling multi-GPU resident runs."
    )
