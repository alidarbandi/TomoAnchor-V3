from __future__ import annotations

import gc
import sys
from pathlib import Path

import pytest


PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))


@pytest.fixture(autouse=True)
def _release_cupy_kernel_caches_after_test():
    yield
    _release_cupy_kernel_caches()


def pytest_sessionfinish(session, exitstatus) -> None:  # noqa: ANN001
    """Release cached CuPy RawKernel objects before CUDA context teardown.

    CuPy 13.x on Windows can report CUDA_ERROR_INVALID_HANDLE during interpreter
    shutdown if RawKernel objects survive until extension-module destruction.
    Clearing TomoAnchor's project-level caches here keeps the actual pytest exit
    code aligned with the test results.
    """
    _release_cupy_kernel_caches()


def _release_cupy_kernel_caches() -> None:
    try:
        from src.gpu_projector_matched import _KERNELS

        _KERNELS.clear()
    except Exception:
        pass
    try:
        from src.gpu_tv_kernels import _kernel

        cache_clear = getattr(_kernel, "cache_clear", None)
        if callable(cache_clear):
            cache_clear()
    except Exception:
        pass
    gc.collect()
