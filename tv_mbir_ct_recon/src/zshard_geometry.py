from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from .geometry_tigre import GeometryParams


@dataclass(frozen=True)
class VolumeShard:
    index: int
    z_start: int
    z_stop: int
    global_volume_shape: tuple[int, int, int]
    gpu_id: int | None = None

    @property
    def z_slices(self) -> int:
        return int(self.z_stop) - int(self.z_start)

    @property
    def local_shape(self) -> tuple[int, int, int]:
        return (self.z_slices, int(self.global_volume_shape[1]), int(self.global_volume_shape[2]))

    def to_dict(self) -> dict[str, object]:
        return {
            "index": int(self.index),
            "z_start": int(self.z_start),
            "z_stop": int(self.z_stop),
            "z_slices": int(self.z_slices),
            "global_volume_shape": list(self.global_volume_shape),
            "gpu_id": None if self.gpu_id is None else int(self.gpu_id),
        }


def partition_volume_z(
    volume_shape: Sequence[int],
    shard_count: int | str,
    min_slices: int = 1,
    *,
    gpu_ids: Sequence[int] | None = None,
) -> tuple[VolumeShard, ...]:
    shape = _normalize_shape(volume_shape)
    nz = shape[0]
    min_slices = max(1, int(min_slices))
    if isinstance(shard_count, str) and str(shard_count).strip().lower() == "auto":
        gpu_count = max(1, len(tuple(gpu_ids or ())))
        requested = max(1, min(nz, gpu_count * max(1, (nz + max(min_slices, 128) - 1) // max(min_slices, 128))))
    else:
        requested = _resolve_shard_count(shard_count, nz, min_slices)
    if requested <= 0:
        raise ValueError("shard_count must resolve to at least one shard.")
    if requested * min_slices > nz:
        requested = max(1, nz // min_slices)
    requested = max(1, min(int(requested), nz))

    base = nz // requested
    remainder = nz % requested
    gpu_cycle = tuple(int(gpu_id) for gpu_id in (gpu_ids or ()))
    shards: list[VolumeShard] = []
    start = 0
    for index in range(requested):
        size = base + (1 if index < remainder else 0)
        stop = start + size
        gpu_id = gpu_cycle[index % len(gpu_cycle)] if gpu_cycle else None
        shards.append(VolumeShard(index=index, z_start=start, z_stop=stop, global_volume_shape=shape, gpu_id=gpu_id))
        start = stop
    validate_shard_covering(shards, shape)
    return tuple(shards)


def shard_geometry_params(global_params: GeometryParams, shard: VolumeShard) -> GeometryParams:
    validate_shard_covering((shard,), shard.global_volume_shape, allow_partial=True)
    global_shape = tuple(int(value) for value in global_params.volume_voxels)
    if global_shape != tuple(int(value) for value in shard.global_volume_shape):
        raise ValueError(
            f"Shard global shape {shard.global_volume_shape} does not match geometry volume {global_shape}."
        )
    nz_global = int(global_shape[0])
    nz_shard = int(shard.z_slices)
    if nz_shard <= 0:
        raise ValueError(f"Shard {shard.index} has no z slices.")
    dz = float(global_params.voxel_size_mm[0])
    oz, oy, ox = (float(value) for value in global_params.origin_offset_mm)
    z0 = int(shard.z_start)
    oz_shard = oz + (z0 + (nz_shard - 1) / 2.0 - (nz_global - 1) / 2.0) * dz
    return GeometryParams(
        source_detector_distance_mm=float(global_params.source_detector_distance_mm),
        source_origin_distance_mm=float(global_params.source_origin_distance_mm),
        detector_pixel_size_mm=tuple(float(value) for value in global_params.detector_pixel_size_mm),
        detector_pixels=tuple(int(value) for value in global_params.detector_pixels),
        voxel_size_mm=tuple(float(value) for value in global_params.voxel_size_mm),
        volume_voxels=(nz_shard, int(global_shape[1]), int(global_shape[2])),
        detector_offset_pixels=tuple(float(value) for value in global_params.detector_offset_pixels),
        origin_offset_mm=(float(oz_shard), oy, ox),
        center_offset_pixels=float(global_params.center_offset_pixels),
        center_shift_sign=float(global_params.center_shift_sign),
        use_center_correction=bool(global_params.use_center_correction),
        center_offset_method=str(global_params.center_offset_method),
        fdk_filter=str(global_params.fdk_filter),
    )


def validate_shard_covering(
    shards: Sequence[VolumeShard],
    volume_shape: Sequence[int],
    *,
    allow_partial: bool = False,
) -> None:
    shape = _normalize_shape(volume_shape)
    if not shards:
        raise ValueError("At least one volume shard is required.")
    ordered = sorted(shards, key=lambda item: int(item.z_start))
    expected = int(ordered[0].z_start) if allow_partial else 0
    for expected_index, shard in enumerate(ordered):
        if tuple(int(value) for value in shard.global_volume_shape) != shape:
            raise ValueError(f"Shard {shard.index} global shape does not match {shape}.")
        if int(shard.z_start) != expected:
            raise ValueError(f"Shard {shard.index} starts at z={shard.z_start}, expected z={expected}.")
        if int(shard.z_stop) <= int(shard.z_start):
            raise ValueError(f"Shard {shard.index} has an empty or inverted z range.")
        if int(shard.z_stop) > shape[0]:
            raise ValueError(f"Shard {shard.index} extends past global z size {shape[0]}.")
        if not allow_partial and int(shard.index) != expected_index:
            raise ValueError(f"Shard index order is not contiguous at {expected_index}.")
        expected = int(shard.z_stop)
    if not allow_partial and expected != shape[0]:
        raise ValueError(f"Shards cover z=0..{expected}, expected z=0..{shape[0]}.")


def _resolve_shard_count(shard_count: int | str, nz: int, min_slices: int) -> int:
    if isinstance(shard_count, str):
        text = str(shard_count).strip().lower()
        if text == "auto":
            target_slices = max(min_slices, 128)
            return max(1, min(nz, (nz + target_slices - 1) // target_slices))
        return int(text)
    return int(shard_count)


def _normalize_shape(volume_shape: Sequence[int]) -> tuple[int, int, int]:
    shape = tuple(int(value) for value in volume_shape)
    if len(shape) != 3:
        raise ValueError(f"Volume shape must be 3-D z/y/x, got {shape}.")
    if min(shape) <= 0:
        raise ValueError(f"Volume shape must be positive, got {shape}.")
    return shape
