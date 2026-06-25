from __future__ import annotations

from typing import Any

import numpy as np

from .sharded_array import ShardedVolume, xp_device


def gradient_sharded(x: ShardedVolume) -> tuple[ShardedVolume, ShardedVolume, ShardedVolume]:
    gx = x.zeros_like()
    gy = x.zeros_like()
    gz = x.zeros_like()
    for index, array in enumerate(x.shards):
        gx_arr = gx.shards[index]
        gy_arr = gy.shards[index]
        gz_arr = gz.shards[index]
        gx_arr[..., :-1] = array[..., 1:] - array[..., :-1]
        gy_arr[:, :-1, :] = array[:, 1:, :] - array[:, :-1, :]
        if array.shape[0] > 1:
            gz_arr[:-1, :, :] = array[1:, :, :] - array[:-1, :, :]
        if index + 1 < len(x.shards):
            with xp_device(x.xp, x.volume_shards[index].gpu_id):
                next_first = x.xp.asarray(x.shards[index + 1][0, :, :])
                gz_arr[-1, :, :] = next_first - array[-1, :, :]
    return gx, gy, gz


def gradient_adjoint_sharded(px: ShardedVolume, py: ShardedVolume, pz: ShardedVolume) -> ShardedVolume:
    out = px.zeros_like()
    for index, out_arr in enumerate(out.shards):
        px_arr = px.shards[index]
        py_arr = py.shards[index]
        pz_arr = pz.shards[index]
        out_arr[..., :-1] -= px_arr[..., :-1]
        out_arr[..., 1:] += px_arr[..., :-1]
        out_arr[:, :-1, :] -= py_arr[:, :-1, :]
        out_arr[:, 1:, :] += py_arr[:, :-1, :]
        if out_arr.shape[0] > 1:
            out_arr[:-1, :, :] -= pz_arr[:-1, :, :]
            out_arr[1:, :, :] += pz_arr[:-1, :, :]
        if index + 1 < len(out.shards):
            out_arr[-1, :, :] -= pz_arr[-1, :, :]
            with xp_device(out.xp, out.volume_shards[index + 1].gpu_id):
                out.shards[index + 1][0, :, :] += out.xp.asarray(pz_arr[-1, :, :])
    return out


def laplacian_sharded(x: ShardedVolume) -> ShardedVolume:
    gx, gy, gz = gradient_sharded(x)
    return gradient_adjoint_sharded(gx, gy, gz)


def isotropic_shrinkage_sharded(
    gx: ShardedVolume,
    gy: ShardedVolume,
    gz: ShardedVolume,
    threshold: float,
) -> tuple[ShardedVolume, ShardedVolume, ShardedVolume]:
    dx = gx.zeros_like()
    dy = gy.zeros_like()
    dz = gz.zeros_like()
    threshold = float(threshold)
    xp = gx.xp
    for index in range(len(gx.shards)):
        mag = xp.sqrt(gx.shards[index] ** 2 + gy.shards[index] ** 2 + gz.shards[index] ** 2)
        scale = xp.maximum(0.0, 1.0 - threshold / xp.maximum(mag, 1.0e-12))
        dx.shards[index][...] = scale * gx.shards[index]
        dy.shards[index][...] = scale * gy.shards[index]
        dz.shards[index][...] = scale * gz.shards[index]
    return dx, dy, dz


def tv_norm_sharded(x: ShardedVolume, epsilon: float = 1.0e-8) -> float:
    gx, gy, gz = gradient_sharded(x)
    total = 0.0
    xp = x.xp
    for ax, ay, az in zip(gx.shards, gy.shards, gz.shards):
        value = xp.sum(xp.sqrt(ax * ax + ay * ay + az * az + float(epsilon) * float(epsilon)))
        get = getattr(value, "get", None)
        total += float(get() if callable(get) else value)
    return float(total)


def tv_adjointness_error_sharded(x: ShardedVolume, seed: int = 17) -> float:
    rng = np.random.default_rng(seed)
    gx, gy, gz = gradient_sharded(x)
    px = gx.zeros_like()
    py = gy.zeros_like()
    pz = gz.zeros_like()
    for volume in (px, py, pz):
        for array in volume.shards:
            array[...] = _as_xp(volume.xp, rng.standard_normal(array.shape).astype(np.float32))
    lhs = gx.dot(px) + gy.dot(py) + gz.dot(pz)
    adj = gradient_adjoint_sharded(px, py, pz)
    rhs = x.dot(adj)
    return abs(lhs - rhs) / max(abs(lhs), abs(rhs), 1.0)


def _as_xp(xp: Any, array: np.ndarray):
    if xp is np:
        return array
    return xp.asarray(array, dtype=xp.float32)
