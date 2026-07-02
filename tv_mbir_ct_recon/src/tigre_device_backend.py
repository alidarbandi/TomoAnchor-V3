from __future__ import annotations

import copy
from dataclasses import dataclass
from importlib import import_module
from typing import Any, Callable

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
        self._log(info.message)

    def as_projection_array(self, projections: Any, output_device_id: int | None = None):
        with xp_device(self.cp, output_device_id):
            return self.cp.ascontiguousarray(self.cp.asarray(projections, dtype=self.cp.float32))

    def forward_shard(self, volume: Any, geo: Any, angles: np.ndarray, output_device_id: int | None = None):
        geox, angle_array = self._prepared_geometry_and_angles(geo, angles)
        gpuids = self._gpuids_for_forward(angle_array.shape[0])
        volume = self.cp.ascontiguousarray(self.cp.asarray(volume, dtype=self.cp.float32))
        expected_shape = tuple(int(value) for value in geox.nVoxel)
        if tuple(int(value) for value in volume.shape) != expected_shape:
            raise ValueError(f"Device TIGRE Ax volume shape {volume.shape} does not match geo.nVoxel {expected_shape}.")
        rows, cols = (int(value) for value in geox.nDetector)
        with self._output_device(output_device_id, volume):
            out = self.cp.empty((len(angle_array), rows, cols), dtype=self.cp.float32)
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
        return out

    def backproject_shard(
        self,
        projections: Any,
        geo: Any,
        angles: np.ndarray,
        output_device_id: int | None = None,
    ):
        geox, angle_array = self._prepared_geometry_and_angles(geo, angles)
        gpuids = self._gpuids_for_backprojection(int(geox.nVoxel[0]))
        projections = self.cp.ascontiguousarray(self.cp.asarray(projections, dtype=self.cp.float32))
        expected_shape = (int(angle_array.shape[0]), int(geox.nDetector[0]), int(geox.nDetector[1]))
        if tuple(int(value) for value in projections.shape) != expected_shape:
            raise ValueError(
                f"Device TIGRE Atb projection shape {tuple(projections.shape)} does not match {expected_shape}."
            )
        with self._output_device(output_device_id, projections):
            out = self.cp.empty(tuple(int(value) for value in geox.nVoxel), dtype=self.cp.float32)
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
        return out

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
