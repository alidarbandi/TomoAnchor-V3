from __future__ import annotations

import atexit
from functools import lru_cache
from typing import Any

import numpy as np

from .gpu_runtime import require_cupy


_COMMON_DEVICE_CODE = r"""
#include <cuda_fp16.h>
extern "C" __global__
void tv_dual_update_f32(
    const float* x,
    float* px,
    float* py,
    float* pz,
    const int nz,
    const int ny,
    const int nx,
    const float sigma,
    const float radius,
    const long long n
) {
    long long idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= n) return;
    int ix = idx % nx;
    int iy = (idx / nx) % ny;
    int iz = idx / (nx * ny);
    float gx = 0.0f;
    float gy = 0.0f;
    float gz = 0.0f;
    if (ix + 1 < nx) gx = x[idx + 1] - x[idx];
    if (iy + 1 < ny) gy = x[idx + nx] - x[idx];
    if (iz + 1 < nz) gz = x[idx + nx * ny] - x[idx];
    if (radius <= 0.0f) {
        px[idx] = 0.0f;
        py[idx] = 0.0f;
        pz[idx] = 0.0f;
        return;
    }
    float vx = px[idx] + sigma * gx;
    float vy = py[idx] + sigma * gy;
    float vz = pz[idx] + sigma * gz;
    float mag = sqrtf(vx * vx + vy * vy + vz * vz);
    float scale = fmaxf(1.0f, mag / radius);
    px[idx] = vx / scale;
    py[idx] = vy / scale;
    pz[idx] = vz / scale;
}

extern "C" __global__
void tv_dual_update_f16(
    const float* x,
    __half* px,
    __half* py,
    __half* pz,
    const int nz,
    const int ny,
    const int nx,
    const float sigma,
    const float radius,
    const long long n
) {
    long long idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= n) return;
    int ix = idx % nx;
    int iy = (idx / nx) % ny;
    int iz = idx / (nx * ny);
    float gx = 0.0f;
    float gy = 0.0f;
    float gz = 0.0f;
    if (ix + 1 < nx) gx = x[idx + 1] - x[idx];
    if (iy + 1 < ny) gy = x[idx + nx] - x[idx];
    if (iz + 1 < nz) gz = x[idx + nx * ny] - x[idx];
    if (radius <= 0.0f) {
        px[idx] = __float2half_rn(0.0f);
        py[idx] = __float2half_rn(0.0f);
        pz[idx] = __float2half_rn(0.0f);
        return;
    }
    float vx = __half2float(px[idx]) + sigma * gx;
    float vy = __half2float(py[idx]) + sigma * gy;
    float vz = __half2float(pz[idx]) + sigma * gz;
    float mag = sqrtf(vx * vx + vy * vy + vz * vz);
    float scale = fmaxf(1.0f, mag / radius);
    px[idx] = __float2half_rn(vx / scale);
    py[idx] = __float2half_rn(vy / scale);
    pz[idx] = __float2half_rn(vz / scale);
}

extern "C" __global__
void add_tv_adjoint_f32(
    float* g,
    const float* px,
    const float* py,
    const float* pz,
    const int nz,
    const int ny,
    const int nx,
    const long long n
) {
    long long idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= n) return;
    int ix = idx % nx;
    int iy = (idx / nx) % ny;
    int iz = idx / (nx * ny);
    float value = 0.0f;
    if (ix + 1 < nx) value -= px[idx];
    if (ix > 0) value += px[idx - 1];
    if (iy + 1 < ny) value -= py[idx];
    if (iy > 0) value += py[idx - nx];
    if (iz + 1 < nz) value -= pz[idx];
    if (iz > 0) value += pz[idx - nx * ny];
    g[idx] += value;
}

extern "C" __global__
void add_tv_adjoint_f16(
    float* g,
    const __half* px,
    const __half* py,
    const __half* pz,
    const int nz,
    const int ny,
    const int nx,
    const long long n
) {
    long long idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= n) return;
    int ix = idx % nx;
    int iy = (idx / nx) % ny;
    int iz = idx / (nx * ny);
    float value = 0.0f;
    if (ix + 1 < nx) value -= __half2float(px[idx]);
    if (ix > 0) value += __half2float(px[idx - 1]);
    if (iy + 1 < ny) value -= __half2float(py[idx]);
    if (iy > 0) value += __half2float(py[idx - nx]);
    if (iz + 1 < nz) value -= __half2float(pz[idx]);
    if (iz > 0) value += __half2float(pz[idx - nx * ny]);
    g[idx] += value;
}

extern "C" __global__
void primal_update_reduce(
    float* x,
    float* x_bar,
    float* x_old,
    const float* g,
    float* sums,
    const float tau,
    const float theta,
    const int positivity,
    const long long n
) {
    long long idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= n) return;
    float old_value = x[idx];
    float new_value = old_value - tau * g[idx];
    if (positivity && new_value < 0.0f) new_value = 0.0f;
    float delta = new_value - old_value;
    x_old[idx] = old_value;
    x[idx] = new_value;
    x_bar[idx] = new_value + theta * delta;
    atomicAdd(&sums[0], delta * delta);
    atomicAdd(&sums[1], old_value * old_value);
}

extern "C" __global__
void tv_norm_reduce(
    const float* x,
    float* sums,
    const int nz,
    const int ny,
    const int nx,
    const float epsilon,
    const long long n
) {
    long long idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= n) return;
    int ix = idx % nx;
    int iy = (idx / nx) % ny;
    int iz = idx / (nx * ny);
    float gx = 0.0f;
    float gy = 0.0f;
    float gz = 0.0f;
    if (ix + 1 < nx) gx = x[idx + 1] - x[idx];
    if (iy + 1 < ny) gy = x[idx + nx] - x[idx];
    if (iz + 1 < nz) gz = x[idx + nx * ny] - x[idx];
    atomicAdd(&sums[0], sqrtf(gx * gx + gy * gy + gz * gz + epsilon * epsilon));
}
"""


def update_tv_dual_inplace(x_bar: Any, px: Any, py: Any, pz: Any, *, sigma: float, radius: float) -> None:
    cp = require_cupy()
    x_bar = cp.asarray(x_bar, dtype=cp.float32)
    n, shape = _volume_n_shape(x_bar)
    kernel = _kernel("tv_dual_update_f16" if px.dtype == cp.float16 else "tv_dual_update_f32")
    kernel(
        _grid(n),
        (_BLOCK_SIZE,),
        (
            x_bar,
            px,
            py,
            pz,
            np.int32(shape[0]),
            np.int32(shape[1]),
            np.int32(shape[2]),
            np.float32(sigma),
            np.float32(radius),
            np.int64(n),
        ),
    )


def add_tv_adjoint_inplace(g: Any, px: Any, py: Any, pz: Any) -> None:
    cp = require_cupy()
    g = cp.asarray(g, dtype=cp.float32)
    n, shape = _volume_n_shape(g)
    kernel = _kernel("add_tv_adjoint_f16" if px.dtype == cp.float16 else "add_tv_adjoint_f32")
    kernel(
        _grid(n),
        (_BLOCK_SIZE,),
        (g, px, py, pz, np.int32(shape[0]), np.int32(shape[1]), np.int32(shape[2]), np.int64(n)),
    )


def primal_update_inplace(
    x: Any,
    x_bar: Any,
    x_old: Any,
    g: Any,
    *,
    tau: float,
    theta: float,
    positivity: bool,
) -> float:
    cp = require_cupy()
    n, _shape = _volume_n_shape(x)
    sums = cp.zeros((2,), dtype=cp.float32)
    _kernel("primal_update_reduce")(
        _grid(n),
        (_BLOCK_SIZE,),
        (x, x_bar, x_old, g, sums, np.float32(tau), np.float32(theta), np.int32(bool(positivity)), np.int64(n)),
    )
    delta_norm = cp.sqrt(sums[0])
    reference_norm = cp.sqrt(cp.maximum(sums[1], cp.float32(1.0e-24)))
    return float((delta_norm / reference_norm).get())


def tv_norm_isotropic_gpu(x: Any, *, epsilon: float = 1e-8) -> float:
    cp = require_cupy()
    x = cp.asarray(x, dtype=cp.float32)
    n, shape = _volume_n_shape(x)
    sums = cp.zeros((1,), dtype=cp.float32)
    _kernel("tv_norm_reduce")(
        _grid(n),
        (_BLOCK_SIZE,),
        (x, sums, np.int32(shape[0]), np.int32(shape[1]), np.int32(shape[2]), np.float32(epsilon), np.int64(n)),
    )
    return float(sums[0].get())


def add_gradient_laplacian_inplace(out: Any, x: Any, scratch_dual: tuple[Any, Any, Any]) -> None:
    px, py, pz = scratch_dual
    px.fill(0)
    py.fill(0)
    pz.fill(0)
    update_tv_dual_inplace(x, px, py, pz, sigma=1.0, radius=1.0e20)
    add_tv_adjoint_inplace(out, px, py, pz)


_BLOCK_SIZE = 256


@lru_cache(maxsize=None)
def _kernel(name: str):
    cp = require_cupy()
    return cp.RawKernel(_COMMON_DEVICE_CODE, name, options=("--std=c++11",), backend="nvrtc")


def _volume_n_shape(array: Any) -> tuple[int, tuple[int, int, int]]:
    if int(array.ndim) != 3:
        raise ValueError(f"Expected a 3-D GPU volume, got shape {tuple(array.shape)}")
    shape = tuple(int(value) for value in array.shape)
    return int(shape[0] * shape[1] * shape[2]), shape


def _grid(n: int) -> tuple[int]:
    return (max(1, (int(n) + _BLOCK_SIZE - 1) // _BLOCK_SIZE),)


def _clear_kernel_cache() -> None:
    try:
        cache_clear = getattr(_kernel, "cache_clear", None)
        if callable(cache_clear):
            cache_clear()
    except Exception:
        pass


atexit.register(_clear_kernel_cache)
