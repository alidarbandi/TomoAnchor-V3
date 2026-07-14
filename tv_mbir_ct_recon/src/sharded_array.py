from __future__ import annotations

import os
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np

from .zshard_geometry import VolumeShard, partition_volume_z, validate_shard_covering


@dataclass
class ShardedVolume:
    shards: tuple[Any, ...]
    volume_shards: tuple[VolumeShard, ...]
    xp: Any = np

    def __post_init__(self) -> None:
        if len(self.shards) != len(self.volume_shards):
            raise ValueError("Number of arrays and volume shards must match.")
        if self.volume_shards:
            validate_shard_covering(self.volume_shards, self.volume_shards[0].global_volume_shape)
        for array, shard in zip(self.shards, self.volume_shards):
            if tuple(int(value) for value in array.shape) != tuple(int(value) for value in shard.local_shape):
                raise ValueError(f"Shard {shard.index} has shape {array.shape}, expected {shard.local_shape}.")

    @property
    def global_shape(self) -> tuple[int, int, int]:
        return tuple(int(value) for value in self.volume_shards[0].global_volume_shape)

    @property
    def dtype(self):
        return self.shards[0].dtype

    @classmethod
    def from_numpy(
        cls,
        volume: np.ndarray,
        volume_shards: Sequence[VolumeShard],
        *,
        xp: Any = np,
        dtype: Any = np.float32,
    ) -> "ShardedVolume":
        array = np.ascontiguousarray(volume, dtype=dtype)
        pieces = []
        for shard in volume_shards:
            piece = np.ascontiguousarray(array[int(shard.z_start) : int(shard.z_stop)], dtype=dtype)
            pieces.append(_as_xp_array(piece, xp, dtype=dtype, gpu_id=shard.gpu_id))
        return cls(tuple(pieces), tuple(volume_shards), xp)

    @classmethod
    def zeros(
        cls,
        volume_shards: Sequence[VolumeShard],
        *,
        xp: Any = np,
        dtype: Any = np.float32,
    ) -> "ShardedVolume":
        pieces = []
        for shard in volume_shards:
            with xp_device(xp, shard.gpu_id):
                pieces.append(xp.zeros(shard.local_shape, dtype=_xp_dtype(xp, dtype)))
        return cls(tuple(pieces), tuple(volume_shards), xp)

    def zeros_like(self) -> "ShardedVolume":
        return ShardedVolume(tuple(self.xp.zeros_like(array) for array in self.shards), self.volume_shards, self.xp)

    def copy(self) -> "ShardedVolume":
        return ShardedVolume(tuple(array.copy() for array in self.shards), self.volume_shards, self.xp)

    def concat_to_numpy(self) -> np.ndarray:
        pieces = [_to_numpy(array) for array in self.shards]
        return np.ascontiguousarray(np.concatenate(pieces, axis=0), dtype=np.float32)

    def slice_to_numpy(self, view: str, slice_index: int) -> np.ndarray:
        shape = self.global_shape
        view_text = str(view or "Axial").strip().lower()
        if view_text.startswith("cor"):
            index = min(max(int(slice_index), 0), shape[1] - 1)
            pieces = [_to_numpy(array[:, index, :]) for array in self.shards]
            return np.ascontiguousarray(np.concatenate(pieces, axis=0), dtype=np.float32)
        if view_text.startswith("sag"):
            index = min(max(int(slice_index), 0), shape[2] - 1)
            pieces = [_to_numpy(array[:, :, index]) for array in self.shards]
            return np.ascontiguousarray(np.concatenate(pieces, axis=0), dtype=np.float32)
        index = min(max(int(slice_index), 0), shape[0] - 1)
        for array, shard in zip(self.shards, self.volume_shards):
            if int(shard.z_start) <= index < int(shard.z_stop):
                local_index = index - int(shard.z_start)
                return np.ascontiguousarray(_to_numpy(array[local_index]), dtype=np.float32)
        raise ValueError(f"No shard contains axial slice {index}.")

    def fill(self, value: float) -> None:
        for array in self.shards:
            array[...] = value

    def assign(self, other: "ShardedVolume") -> None:
        _require_compatible(self, other)
        for left, right in zip(self.shards, other.shards):
            left[...] = right

    def scale(self, value: float) -> None:
        for array in self.shards:
            array *= value

    def axpy(self, alpha: float, x: "ShardedVolume") -> None:
        _require_compatible(self, x)
        for dst, src in zip(self.shards, x.shards):
            dst[...] += float(alpha) * src

    def add(self, other: "ShardedVolume") -> "ShardedVolume":
        result = self.copy()
        result.axpy(1.0, other)
        return result

    def subtract(self, other: "ShardedVolume") -> "ShardedVolume":
        result = self.copy()
        result.axpy(-1.0, other)
        return result

    def dot(self, other: "ShardedVolume") -> float:
        _require_compatible(self, other)
        total = 0.0
        for left, right in zip(self.shards, other.shards):
            if self.xp is np:
                value = np.vdot(left.ravel(), right.ravel())
            else:
                value = self.xp.vdot(left.ravel(), right.ravel())
            total += float(_scalar_to_host(value))
        return float(total)

    def norm(self) -> float:
        return float(max(self.dot(self), 0.0) ** 0.5)

    def map(self, fn: Callable[[Any], Any]) -> "ShardedVolume":
        return ShardedVolume(tuple(fn(array) for array in self.shards), self.volume_shards, self.xp)


def make_shards_for_volume(
    volume_shape: Sequence[int],
    shard_count: int | str,
    *,
    min_slices: int = 1,
    gpu_ids: Sequence[int] | None = None,
) -> tuple[VolumeShard, ...]:
    return partition_volume_z(volume_shape, shard_count, min_slices, gpu_ids=gpu_ids)


def visible_cuda_device_ids() -> tuple[int, ...]:
    text = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if not text:
        return ()
    values: list[int] = []
    for token in text.replace(";", ",").split(","):
        token = token.strip()
        if not token:
            continue
        try:
            values.append(int(token))
        except ValueError:
            continue
    return tuple(values)


def linear_combination(
    terms: Sequence[tuple[float, ShardedVolume]],
    *,
    template: ShardedVolume | None = None,
) -> ShardedVolume:
    if not terms and template is None:
        raise ValueError("linear_combination requires at least one term or a template.")
    result = (template or terms[0][1]).zeros_like()
    for alpha, vector in terms:
        result.axpy(float(alpha), vector)
    return result


def xp_device(xp: Any, gpu_id: int | None):
    if xp is np or gpu_id is None:
        return nullcontext()
    cuda = getattr(xp, "cuda", None)
    device_cls = getattr(cuda, "Device", None)
    if device_cls is None:
        return nullcontext()
    return device_cls(int(gpu_id))


def _require_compatible(left: ShardedVolume, right: ShardedVolume) -> None:
    if left.global_shape != right.global_shape or len(left.shards) != len(right.shards):
        raise ValueError("Sharded volumes are not compatible.")
    for left_shard, right_shard in zip(left.volume_shards, right.volume_shards):
        if left_shard != right_shard:
            raise ValueError("Sharded volume partitions differ.")


def _as_xp_array(array: np.ndarray, xp: Any, dtype: Any = np.float32, gpu_id: int | None = None):
    if xp is np:
        return np.ascontiguousarray(array, dtype=dtype)
    with xp_device(xp, gpu_id):
        return xp.asarray(array, dtype=_xp_dtype(xp, dtype))


def _to_numpy(array: Any) -> np.ndarray:
    get = getattr(array, "get", None)
    if callable(get):
        array = get()
    return np.ascontiguousarray(np.asarray(array), dtype=np.float32)


def _scalar_to_host(value: Any) -> float:
    get = getattr(value, "get", None)
    if callable(get):
        value = get()
    return float(value)


def _xp_dtype(xp: Any, dtype: Any):
    if dtype in {np.float64, "float64"}:
        return getattr(xp, "float64", np.float64)
    if dtype in {np.float16, "float16"}:
        return getattr(xp, "float16", np.float16)
    return getattr(xp, "float32", np.float32)
