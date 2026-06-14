from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Protocol, Sequence

from .geometry_tigre import GeometryParams
from .gpu_runtime import GPUResidentRuntimeError, require_cupy


class DeviceProjectorUnavailable(GPUResidentRuntimeError):
    """Raised when no true device-resident CT projector backend is available."""


class GPUProjectorBackend(Protocol):
    volume_shape: tuple[int, int, int]
    projection_shape: tuple[int, int, int]

    def forward_batch(self, x_dev: Any, angle_indices: slice | Sequence[int], out_y_dev: Any) -> None:
        ...

    def backproject_batch(
        self,
        q_batch_dev: Any,
        angle_indices: slice | Sequence[int],
        out_g_dev: Any,
        *,
        accumulate: bool = True,
    ) -> None:
        ...

    def estimate_memory(self, batch_views: int) -> dict[str, float]:
        ...

    def close(self) -> None:
        ...


@dataclass
class SyntheticSumProjector:
    """Small matched GPU projector for resident-PDHG tests.

    The operator maps `(z, y, x)` to `(views, y, x)` by summing along z with a
    deterministic per-view weight. It is not a CT model; it only exercises the
    resident solver, exact batching, dual updates, and checkpoint paths.
    """

    volume_shape: tuple[int, int, int]
    view_count: int
    cp: Any | None = None

    def __post_init__(self) -> None:
        self.cp = self.cp or require_cupy()
        self.volume_shape = tuple(int(value) for value in self.volume_shape)
        nz, ny, nx = self.volume_shape
        self.projection_shape = (int(self.view_count), int(ny), int(nx))
        weights = self.cp.linspace(0.75, 1.25, int(self.view_count), dtype=self.cp.float32)
        self.view_weights_dev = weights
        self._z_scale = self.cp.float32(1.0 / max(float(nz) ** 0.5, 1.0))

    def forward_batch(self, x_dev: Any, angle_indices: slice | Sequence[int], out_y_dev: Any) -> None:
        weights = self._weights_for(angle_indices)
        summed = self.cp.sum(x_dev, axis=0, dtype=self.cp.float32) * self._z_scale
        out_y_dev[...] = weights[:, None, None] * summed[None, :, :]

    def backproject_batch(
        self,
        q_batch_dev: Any,
        angle_indices: slice | Sequence[int],
        out_g_dev: Any,
        *,
        accumulate: bool = True,
    ) -> None:
        weights = self._weights_for(angle_indices)
        plane = self.cp.sum(q_batch_dev * weights[:, None, None], axis=0, dtype=self.cp.float32) * self._z_scale
        if not accumulate:
            out_g_dev.fill(0)
        out_g_dev[...] += plane[None, :, :]

    def estimate_memory(self, batch_views: int) -> dict[str, float]:
        nz, ny, nx = self.volume_shape
        bytes_per_float = 4.0
        batch_bytes = max(1, int(batch_views)) * ny * nx * bytes_per_float
        volume_bytes = nz * ny * nx * bytes_per_float
        return {"batch_gb": batch_bytes / 1024.0**3, "scratch_gb": volume_bytes / 1024.0**3}

    def close(self) -> None:
        return None

    def _weights_for(self, angle_indices: slice | Sequence[int]):
        if isinstance(angle_indices, slice):
            return self.view_weights_dev[angle_indices]
        return self.view_weights_dev[self.cp.asarray([int(index) for index in angle_indices], dtype=self.cp.int64)]


class TigreGPUProjectorBackend:
    """Placeholder for a true device-resident TIGRE/CUDA bridge.

    The existing TomoAnchor TIGRE wrapper converts inputs and outputs through
    NumPy host arrays. This backend therefore refuses to run until a real
    CuPy/DLPack/raw-pointer projector bridge or matched custom CUDA projector is
    implemented.
    """

    def __init__(
        self,
        params: GeometryParams,
        angles_rad,
        *,
        allow_hybrid_staging: bool = False,
    ) -> None:
        self.params = params
        self.angles_rad = angles_rad
        self.volume_shape = tuple(int(value) for value in params.volume_voxels)
        self.projection_shape = (
            len(angles_rad),
            int(params.detector_pixels[0]),
            int(params.detector_pixels[1]),
        )
        if not allow_hybrid_staging:
            raise DeviceProjectorUnavailable(
                "solver=pdhg_gpu_resident requires a true GPU-array -> projector -> GPU-array backend. "
                "The current TIGRE Python wrapper in TomoAnchor stages full arrays through NumPy host memory, "
                "so it cannot be used for true resident mode. Add a CuPy/DLPack/raw-device-pointer TIGRE bridge "
                "or a matched custom CUDA cone-beam projector before running real CT data with this solver."
            )
        raise DeviceProjectorUnavailable(
            "Hybrid host-staged TIGRE is intentionally not implemented under the true resident solver name. "
            "Use an explicitly named hybrid experimental mode if host staging is desired."
        )

    def forward_batch(self, x_dev: Any, angle_indices: slice | Sequence[int], out_y_dev: Any) -> None:
        raise DeviceProjectorUnavailable("No true device-resident TIGRE projector backend is available.")

    def backproject_batch(
        self,
        q_batch_dev: Any,
        angle_indices: slice | Sequence[int],
        out_g_dev: Any,
        *,
        accumulate: bool = True,
    ) -> None:
        raise DeviceProjectorUnavailable("No true device-resident TIGRE backprojector backend is available.")

    def estimate_memory(self, batch_views: int) -> dict[str, float]:
        return {}

    def close(self) -> None:
        return None


def iter_contiguous_angle_batches(total_views: int, batch_views: int) -> Iterable[slice]:
    total_views = max(0, int(total_views))
    batch_views = max(1, int(batch_views))
    for start in range(0, total_views, batch_views):
        yield slice(start, min(total_views, start + batch_views))


def batch_length(batch: slice | Sequence[int]) -> int:
    if isinstance(batch, slice):
        start = 0 if batch.start is None else int(batch.start)
        stop = start if batch.stop is None else int(batch.stop)
        step = 1 if batch.step is None else int(batch.step)
        return max(0, (stop - start + step - 1) // step)
    return len(batch)
