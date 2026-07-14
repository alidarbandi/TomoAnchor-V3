from __future__ import annotations

import copy
import os
from dataclasses import dataclass
from importlib import import_module
from typing import Any, Callable, Sequence

import numpy as np

from .sharded_array import xp_device


class DeviceTigreBackendUnavailable(RuntimeError):
    pass


@dataclass(frozen=True)
class DeviceTigreBackendInfo:
    available: bool
    message: str


def device_tigre_backend_info() -> DeviceTigreBackendInfo:
    try:
        import cupy  # noqa: F401
    except Exception as exc:
        return DeviceTigreBackendInfo(False, f"CuPy is not importable: {exc}")
    try:
        import_module("tomoanchor_tigre_device_ax")
        import_module("tomoanchor_tigre_device_atb")
    except Exception as exc:
        return DeviceTigreBackendInfo(
            False,
            "Native TIGRE device-pointer bridge modules are not importable. "
            "Check local build tools with: "
            "python tools/build_tigre_device_backend.py --preflight-only. "
            "Then build it with: "
            "python tools/build_tigre_device_backend.py --tigre-source tools/TIGRE. "
            f"Import error: {exc}",
        )
    return DeviceTigreBackendInfo(True, "Native TIGRE device-pointer bridge is available.")


class DeviceTigreBackend:
    def __init__(self, gpuids: Any, logger: Callable[[str], None] | None = None) -> None:
        info = device_tigre_backend_info()
        if not info.available:
            raise DeviceTigreBackendUnavailable(info.message)
        import cupy as cp

        self.cp = cp
        self.ax_extension = import_module("tomoanchor_tigre_device_ax")
        self.atb_extension = import_module("tomoanchor_tigre_device_atb")
        self.gpuids = gpuids
        self.logger = logger
        self.selected_gpu_ids = _gpu_ids_from_selection(gpuids)
        self._pool_flush_fraction = _pool_flush_fraction()
        self._low_headroom_logged: set[int] = set()
        self._log(info.message)

    def as_projection_array(self, projections: Any, output_device_id: int | None = None):
        with xp_device(self.cp, output_device_id):
            return self.cp.ascontiguousarray(self.cp.asarray(projections, dtype=self.cp.float32))

    def ensure_device_float32_contiguous(self, array: Any, gpu_id: int | None = None):
        with xp_device(self.cp, gpu_id):
            module = self.cp.get_array_module(array)
            if module is self.cp:
                out = array
                if gpu_id is not None and _array_device_id(out) != int(gpu_id):
                    out = self.cp.asarray(out, dtype=self.cp.float32)
                if out.dtype != self.cp.float32:
                    out = out.astype(self.cp.float32, copy=False)
                if not out.flags.c_contiguous:
                    out = self.cp.ascontiguousarray(out)
                return out
            return self.cp.ascontiguousarray(self.cp.asarray(array, dtype=self.cp.float32))

    def validate_device_output(self, array: Any, shape: tuple[int, ...], dtype: Any = None, gpu_id: int | None = None) -> None:
        if self.cp.get_array_module(array) is not self.cp:
            raise TypeError("Device TIGRE output buffer must be a CuPy array.")
        expected_dtype = self.cp.dtype(dtype or self.cp.float32)
        if tuple(int(value) for value in array.shape) != tuple(int(value) for value in shape):
            raise ValueError(f"Device TIGRE output shape {tuple(array.shape)} does not match expected {tuple(shape)}.")
        if self.cp.dtype(array.dtype) != expected_dtype:
            raise ValueError(f"Device TIGRE output dtype {array.dtype} does not match expected {expected_dtype}.")
        if not array.flags.c_contiguous:
            raise ValueError("Device TIGRE output buffer must be C-contiguous.")
        if gpu_id is not None and _array_device_id(array) != int(gpu_id):
            raise ValueError(f"Device TIGRE output buffer is on GPU {_array_device_id(array)}, expected GPU {gpu_id}.")

    def forward_shard(self, volume: Any, geo: Any, angles: np.ndarray, output_device_id: int | None = None):
        geox, angle_array = self._prepared_geometry_and_angles(geo, angles)
        gpuids = self._gpuids_for_forward(angle_array.shape[0])
        volume = self.ensure_device_float32_contiguous(volume, gpu_id=output_device_id)
        expected_shape = tuple(int(value) for value in geox.nVoxel)
        if tuple(int(value) for value in volume.shape) != expected_shape:
            raise ValueError(f"Device TIGRE Ax volume shape {volume.shape} does not match geo.nVoxel {expected_shape}.")
        rows, cols = (int(value) for value in geox.nDetector)
        with self._output_device(output_device_id, volume):
            out = self.cp.empty((len(angle_array), rows, cols), dtype=self.cp.float32)
        self.forward_shard_into(volume, geox, angle_array, out, output_device_id=output_device_id, prepared=(geox, angle_array, gpuids))
        return out

    def forward_shard_into(
        self,
        volume: Any,
        geo: Any,
        angles: np.ndarray,
        out: Any,
        *,
        output_device_id: int | None = None,
        prepared: tuple[Any, np.ndarray, Any] | None = None,
    ) -> None:
        if prepared is None:
            geox, angle_array = self._prepared_geometry_and_angles(geo, angles)
            gpuids = self._gpuids_for_forward(angle_array.shape[0])
        else:
            geox, angle_array, gpuids = prepared
        output_device_id = output_device_id if output_device_id is not None else _array_device_id(out)
        volume = self.ensure_device_float32_contiguous(volume, gpu_id=output_device_id)
        expected_shape = tuple(int(value) for value in geox.nVoxel)
        if tuple(int(value) for value in volume.shape) != expected_shape:
            raise ValueError(f"Device TIGRE Ax volume shape {volume.shape} does not match geo.nVoxel {expected_shape}.")
        rows, cols = (int(value) for value in geox.nDetector)
        self.validate_device_output(out, (len(angle_array), rows, cols), self.cp.float32, output_device_id)
        self._flush_cuda_pools_if_low_headroom((output_device_id,))
        self.ax_extension.ax_device(
            int(volume.data.ptr),
            int(out.data.ptr),
            tuple(int(value) for value in volume.shape),
            geox,
            angle_array,
            "Siddon",
            str(getattr(geox, "mode", "cone")),
            gpuids,
        )
        return None

    def backproject_shard(
        self,
        projections: Any,
        geo: Any,
        angles: np.ndarray,
        output_device_id: int | None = None,
    ):
        geox, angle_array = self._prepared_geometry_and_angles(geo, angles)
        gpuids = self._gpuids_for_backprojection(int(geox.nVoxel[0]))
        projections = self.ensure_device_float32_contiguous(projections, gpu_id=output_device_id)
        expected_shape = (int(angle_array.shape[0]), int(geox.nDetector[0]), int(geox.nDetector[1]))
        if tuple(int(value) for value in projections.shape) != expected_shape:
            raise ValueError(
                f"Device TIGRE Atb projection shape {tuple(projections.shape)} does not match {expected_shape}."
            )
        with self._output_device(output_device_id, projections):
            out = self.cp.empty(tuple(int(value) for value in geox.nVoxel), dtype=self.cp.float32)
        self.backproject_shard_into(projections, geox, angle_array, out, output_device_id=output_device_id, prepared=(geox, angle_array, gpuids))
        return out

    def backproject_shard_into(
        self,
        projections: Any,
        geo: Any,
        angles: np.ndarray,
        out: Any,
        *,
        output_device_id: int | None = None,
        prepared: tuple[Any, np.ndarray, Any] | None = None,
    ) -> None:
        if prepared is None:
            geox, angle_array = self._prepared_geometry_and_angles(geo, angles)
            gpuids = self._gpuids_for_backprojection(int(geox.nVoxel[0]))
        else:
            geox, angle_array, gpuids = prepared
        output_device_id = output_device_id if output_device_id is not None else _array_device_id(out)
        projections = self.ensure_device_float32_contiguous(projections, gpu_id=output_device_id)
        expected_shape = (int(angle_array.shape[0]), int(geox.nDetector[0]), int(geox.nDetector[1]))
        if tuple(int(value) for value in projections.shape) != expected_shape:
            raise ValueError(
                f"Device TIGRE Atb projection shape {tuple(projections.shape)} does not match {expected_shape}."
            )
        self.validate_device_output(out, tuple(int(value) for value in geox.nVoxel), self.cp.float32, output_device_id)
        self._flush_cuda_pools_if_low_headroom((output_device_id,))
        self.atb_extension.atb_device(
            int(projections.data.ptr),
            int(out.data.ptr),
            tuple(int(value) for value in projections.shape),
            geox,
            angle_array,
            "matched",
            str(getattr(geox, "mode", "cone")),
            gpuids,
        )
        return None

    def _prepared_geometry_and_angles(self, geo: Any, angles: np.ndarray) -> tuple[Any, np.ndarray]:
        geox = copy.deepcopy(geo)
        angle_input = np.ascontiguousarray(angles, dtype=np.float32)
        geox.check_geo(angle_input)
        geox.cast_to_single()
        angle_array = np.ascontiguousarray(geox.angles, dtype=np.float32)
        if angle_array.ndim != 2:
            angle_array = np.ascontiguousarray(angle_array.reshape(-1, 1), dtype=np.float32)
        return geox, angle_array

    def _copy_gpuids(self):
        if self.gpuids is not None:
            return copy.deepcopy(self.gpuids)
        from tigre.utilities.gpu import GpuIds

        return GpuIds()

    def _gpuids_for_forward(self, projection_count: int):
        gpuids = self._copy_gpuids()
        if len(gpuids) < 1:
            raise DeviceTigreBackendUnavailable("device_tigre requires at least one CUDA GPU visible to TIGRE.")
        if int(projection_count) < len(gpuids):
            gpuids.devices = list(gpuids.devices[0 : int(projection_count)])
        return gpuids

    def _gpuids_for_backprojection(self, slice_count: int):
        gpuids = self._copy_gpuids()
        if len(gpuids) < 1:
            raise DeviceTigreBackendUnavailable("device_tigre requires at least one CUDA GPU visible to TIGRE.")
        if int(slice_count) < len(gpuids):
            gpuids.devices = list(gpuids.devices[0 : int(slice_count)])
        return gpuids

    def _output_device(self, output_device_id: int | None, fallback_array: Any):
        if output_device_id is not None:
            return xp_device(self.cp, output_device_id)
        device = getattr(fallback_array, "device", None)
        if device is not None:
            return device
        return xp_device(self.cp, None)

    def _log(self, message: str) -> None:
        if self.logger is not None:
            self.logger(message)

    def release_cuda_memory_pools(self, gpu_ids: Sequence[int | None] | None = None) -> None:
        target_gpu_ids = _normalize_gpu_id_sequence(gpu_ids, fallback=self.selected_gpu_ids)
        for gpu_id in target_gpu_ids:
            with xp_device(self.cp, gpu_id):
                try:
                    self.cp.get_default_memory_pool().free_all_blocks()
                except Exception:
                    pass
                try:
                    self.cp.get_default_pinned_memory_pool().free_all_blocks()
                except Exception:
                    pass

    def _flush_cuda_pools_if_low_headroom(self, gpu_ids: Sequence[int | None]) -> None:
        if self._pool_flush_fraction <= 0.0:
            return
        for gpu_id in _normalize_gpu_id_sequence(gpu_ids, fallback=self.selected_gpu_ids):
            with xp_device(self.cp, gpu_id):
                free_before, total_before = self.cp.cuda.runtime.memGetInfo()
            if total_before <= 0:
                continue
            free_fraction_before = float(free_before) / float(total_before)
            if free_fraction_before >= self._pool_flush_fraction:
                continue
            self.release_cuda_memory_pools((gpu_id,))
            with xp_device(self.cp, gpu_id):
                free_after, total_after = self.cp.cuda.runtime.memGetInfo()
            if free_after > free_before:
                self._log(
                    f"Native TIGRE cache release on GPU {gpu_id}: "
                    f"{float(free_before) / 1024.0**3:.2f} -> {float(free_after) / 1024.0**3:.2f} GiB free."
                )
                continue
            if gpu_id not in self._low_headroom_logged:
                self._log(
                    f"Warning: GPU {gpu_id} still has only {float(free_after) / 1024.0**3:.2f}/"
                    f"{float(total_after) / 1024.0**3:.2f} GiB free before a native TIGRE call."
                )
                self._low_headroom_logged.add(gpu_id)


def _array_device_id(array: Any) -> int | None:
    device = getattr(array, "device", None)
    if device is None:
        return None
    return getattr(device, "id", None)


def _gpu_ids_from_selection(gpuids: Any) -> tuple[int, ...]:
    devices = getattr(gpuids, "devices", None)
    if devices is None:
        return ()
    try:
        return tuple(int(gpu_id) for gpu_id in devices)
    except Exception:
        return ()


def _normalize_gpu_id_sequence(gpu_ids: Sequence[int | None] | None, *, fallback: Sequence[int] = ()) -> tuple[int, ...]:
    values = list(gpu_ids or fallback)
    unique: list[int] = []
    for value in values:
        if value is None:
            continue
        gpu_id = int(value)
        if gpu_id not in unique:
            unique.append(gpu_id)
    return tuple(unique)


def _pool_flush_fraction() -> float:
    raw = os.environ.get("TOMOANCHOR_TIGRE_POOL_FLUSH_FREE_FRACTION", "").strip()
    if not raw:
        return 0.55
    try:
        value = float(raw)
    except ValueError:
        return 0.55
    return max(0.0, min(0.95, value))
