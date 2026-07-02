from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Callable, Sequence

import numpy as np

from .cancel_utils import raise_if_cancelled
from .geometry_tigre import GeometryParams, build_tigre_geometry
from .sharded_array import ShardedVolume, xp_device
from .tigre_device_backend import (
    DeviceTigreBackend,
    DeviceTigreBackendUnavailable,
    device_tigre_backend_info,
)
from .tigre_ops import make_tigre_gpuids, tigre_available
from .zshard_geometry import VolumeShard, shard_geometry_params, validate_shard_covering


@dataclass
class ZShardedOperatorTiming:
    forward_calls: int = 0
    backproject_calls: int = 0
    forward_seconds: float = 0.0
    backproject_seconds: float = 0.0


class ZShardedTigreOperator:
    """Global z-sharded TIGRE operator for V3 ADMM-GMRES.

    The operator is globally coupled: forward projections are summed across all
    z-shards before any residual is backprojected into per-shard volumes.
    """

    def __init__(
        self,
        params: GeometryParams,
        angles_rad: np.ndarray,
        volume_shards: Sequence[VolumeShard],
        *,
        gpu_ids: Sequence[int] | None = None,
        use_gpu: bool = True,
        projection_batch_size: int = 32,
        residency_mode: str = "auto",
        require_strict_gpu_residency: bool = False,
        logger: Callable[[str], None] | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> None:
        self.params = params
        self.angles = np.ascontiguousarray(angles_rad, dtype=np.float32)
        self.volume_shards = tuple(volume_shards)
        validate_shard_covering(self.volume_shards, params.volume_voxels)
        self.shard_params = tuple(shard_geometry_params(params, shard) for shard in self.volume_shards)
        self.gpu_ids = tuple(int(gpu_id) for gpu_id in (gpu_ids or ()))
        self.use_gpu = bool(use_gpu)
        self.gpuids = make_tigre_gpuids(self.gpu_ids, self.use_gpu)
        self.projection_batch_size = max(1, int(projection_batch_size))
        self.logger = logger
        self.cancel_check = cancel_check
        self.timing = ZShardedOperatorTiming()
        self.device_backend: DeviceTigreBackend | None = None
        self._device_streamed = False
        self.xp = np
        self.projection_device_id: int | None = self.gpu_ids[0] if self.gpu_ids else None
        self.residency_mode = self._resolve_residency_mode(residency_mode, require_strict_gpu_residency)
        if self.residency_mode == "staged_tigre":
            available, message = tigre_available()
            if not available:
                raise RuntimeError(f"TIGRE import failed for V3 staged_tigre mode: {message}")
        elif self.residency_mode in {"device_tigre", "device_tigre_resident"}:
            self.device_backend = DeviceTigreBackend(self.gpuids, logger=logger)
            if self.residency_mode == "device_tigre_resident":
                self.xp = self.device_backend.cp
            else:
                self._device_streamed = True
        self._geometries = tuple(build_tigre_geometry(params) for params in self.shard_params)

    @property
    def volume_shape(self) -> tuple[int, int, int]:
        return tuple(int(value) for value in self.params.volume_voxels)

    @property
    def projection_shape(self) -> tuple[int, int, int]:
        rows, cols = self.params.detector_pixels
        return (len(self.angles), int(rows), int(cols))

    def iter_angle_batches(self) -> list[np.ndarray]:
        indices = np.arange(len(self.angles), dtype=np.int64)
        return [np.ascontiguousarray(indices[start : start + self.projection_batch_size], dtype=np.int64) for start in range(0, len(indices), self.projection_batch_size)]

    def zeros_sharded_volume(self) -> ShardedVolume:
        return ShardedVolume.zeros(self.volume_shards, xp=self.xp, dtype=np.float32)

    def sharded_from_numpy(self, volume: np.ndarray) -> ShardedVolume:
        return ShardedVolume.from_numpy(volume, self.volume_shards, xp=self.xp, dtype=np.float32)

    def prepare_projection_data(self, projections):
        if self.device_backend is None or self._device_streamed:
            return np.ascontiguousarray(projections, dtype=np.float32)
        return self.device_backend.as_projection_array(projections, output_device_id=self.projection_device_id)

    def forward_sum(self, x_sharded: ShardedVolume, angle_indices: slice | Sequence[int]):
        indices = self._normalize_angle_indices(angle_indices)
        rows, cols = self.params.detector_pixels
        if self._device_streamed:
            if self.device_backend is None:
                raise DeviceTigreBackendUnavailable("device_tigre streamed mode requires the native device backend.")
            cp = self.device_backend.cp
            with xp_device(cp, self.projection_device_id):
                out_gpu = cp.zeros((len(indices), int(rows), int(cols)), dtype=cp.float32)
            for shard_index, (array, geo) in enumerate(zip(x_sharded.shards, self._geometries)):
                raise_if_cancelled(self.cancel_check, "V3 z-sharded TIGRE forward projection cancelled.")
                self._log(
                    f"V3 forward_sum shard {shard_index + 1}/{len(self.volume_shards)}: "
                    f"{len(indices)} views."
                )
                projections = self._forward_shard(
                    array,
                    geo,
                    self.angles[indices],
                    output_device_id=self.projection_device_id,
                )
                out_gpu += projections
                del projections
                self._release_streamed_device_blocks()
            out = _to_numpy(out_gpu)
            del out_gpu
            self._release_streamed_device_blocks()
            return out
        with xp_device(self.xp, self.projection_device_id):
            out = self.xp.zeros((len(indices), int(rows), int(cols)), dtype=_xp_float32(self.xp))
        for shard_index, (array, geo) in enumerate(zip(x_sharded.shards, self._geometries)):
            raise_if_cancelled(self.cancel_check, "V3 z-sharded TIGRE forward projection cancelled.")
            self._log(
                f"V3 forward_sum shard {shard_index + 1}/{len(self.volume_shards)}: "
                f"{len(indices)} views."
            )
            out += self._forward_shard(
                array,
                geo,
                self.angles[indices],
                output_device_id=self.projection_device_id,
            )
        return _ascontiguous_xp(out, self.xp)

    def backproject_to_shards(
        self,
        y_batch: np.ndarray,
        angle_indices: slice | Sequence[int],
        *,
        accumulate: bool = False,
        out: ShardedVolume | None = None,
    ) -> ShardedVolume:
        indices = self._normalize_angle_indices(angle_indices)
        projections = self.prepare_projection_data(y_batch)
        if projections.shape != (len(indices), self.projection_shape[1], self.projection_shape[2]):
            raise ValueError(
                f"Projection batch shape {projections.shape} does not match "
                f"{(len(indices), self.projection_shape[1], self.projection_shape[2])}."
            )
        result = out if out is not None else self.zeros_sharded_volume()
        if not accumulate:
            result.fill(0.0)
        for shard_index, geo in enumerate(self._geometries):
            raise_if_cancelled(self.cancel_check, "V3 z-sharded TIGRE backprojection cancelled.")
            self._log(
                f"V3 backproject_to_shards shard {shard_index + 1}/{len(self.volume_shards)}: "
                f"{len(indices)} views."
            )
            backprojected = self._backproject_shard(
                projections,
                geo,
                self.angles[indices],
                output_device_id=self.volume_shards[shard_index].gpu_id,
            )
            if self._device_streamed:
                backprojected = _to_numpy(backprojected)
                self._release_streamed_device_blocks()
            result.shards[shard_index][...] += backprojected
        return result

    def data_gradient(
        self,
        x_sharded: ShardedVolume,
        b: np.ndarray,
        projection_weights: np.ndarray | None = None,
    ) -> ShardedVolume:
        gradient = self.zeros_sharded_volume()
        projections = self.prepare_projection_data(b)
        for batch_number, batch in enumerate(self.iter_angle_batches(), start=1):
            self._log_batch("data gradient", batch_number, batch)
            residual = self.forward_sum(x_sharded, batch) - _projection_batch(projections, batch, self.xp)
            residual = _apply_projection_weights(residual, projection_weights, squared=True, indices=batch, xp=self.xp)
            self.backproject_to_shards(residual, batch, accumulate=True, out=gradient)
        return gradient

    def normal(self, v_sharded: ShardedVolume, projection_weights: np.ndarray | None = None) -> ShardedVolume:
        out = self.zeros_sharded_volume()
        for batch_number, batch in enumerate(self.iter_angle_batches(), start=1):
            self._log_batch("normal matvec", batch_number, batch)
            y = self.forward_sum(v_sharded, batch)
            y = _apply_projection_weights(y, projection_weights, squared=True, indices=batch, xp=self.xp)
            self.backproject_to_shards(y, batch, accumulate=True, out=out)
        return out

    def data_residual_squared(
        self,
        x_sharded: ShardedVolume,
        b: np.ndarray,
        projection_weights: np.ndarray | None = None,
    ) -> float:
        projections = self.prepare_projection_data(b)
        total = 0.0
        for batch_number, batch in enumerate(self.iter_angle_batches(), start=1):
            self._log_batch("full-data residual", batch_number, batch)
            residual = self.forward_sum(x_sharded, batch) - _projection_batch(projections, batch, self.xp)
            residual = _apply_projection_weights(residual, projection_weights, squared=False, indices=batch, xp=self.xp)
            total += _sum_squared(residual, self.xp)
        return float(total)

    def precompute_btb_rhs(
        self,
        b: np.ndarray,
        projection_weights: np.ndarray | None = None,
    ) -> ShardedVolume:
        rhs = self.zeros_sharded_volume()
        projections = self.prepare_projection_data(b)
        for batch_number, batch in enumerate(self.iter_angle_batches(), start=1):
            self._log_batch("B W^2 b RHS", batch_number, batch)
            weighted = _apply_projection_weights(
                _projection_batch(projections, batch, self.xp),
                projection_weights,
                squared=True,
                indices=batch,
                xp=self.xp,
            )
            self.backproject_to_shards(weighted, batch, accumulate=True, out=rhs)
        return rhs

    def native_adjointness_diagnostic(self, seed: int = 29) -> dict[str, float]:
        rng = np.random.default_rng(seed)
        x = self.sharded_from_numpy(rng.standard_normal(self.volume_shape).astype(np.float32))
        y = self.prepare_projection_data(rng.standard_normal(self.projection_shape).astype(np.float32))
        ax = self.xp.zeros(self.projection_shape, dtype=_xp_float32(self.xp))
        by = self.zeros_sharded_volume()
        for batch in self.iter_angle_batches():
            selector = _batch_selector(batch, self.xp)
            ax[selector] = self.forward_sum(x, batch)
            self.backproject_to_shards(y[selector], batch, accumulate=True, out=by)
        lhs = _dot_arrays(ax, y, self.xp)
        rhs = x.dot(by)
        rel = abs(lhs - rhs) / max(abs(lhs), abs(rhs), 1.0)
        return {"lhs": lhs, "rhs": rhs, "ratio": rhs / lhs if abs(lhs) > 1.0e-12 else float("nan"), "relative_error": rel}

    def report_lines(self) -> list[str]:
        lines = [
            "TomoAnchor V3 TIGRE z-sharded operator",
            "--------------------------------------",
            f"Residency mode: {self.residency_mode}",
            f"Projection shape views/rows/cols: {self.projection_shape}",
            f"Global volume shape z/y/x: {self.volume_shape}",
            f"Projection batch size: {self.projection_batch_size}",
            f"Shard count: {len(self.volume_shards)}",
            f"Selected TIGRE GPUs: {', '.join(str(value) for value in self.gpu_ids) if self.gpu_ids else 'default'}",
            "Global coupling: forward projections are summed across all z-shards before backprojection.",
        ]
        if self.residency_mode == "device_tigre":
            lines.append("Device TIGRE residency: streamed; one z-shard is copied to GPU per native Ax/Atb call.")
        elif self.residency_mode == "device_tigre_resident":
            lines.append("Device TIGRE residency: full; all solver shards remain as CuPy arrays on selected GPUs.")
        for shard in self.volume_shards:
            params = self.shard_params[shard.index]
            lines.append(
                f"Shard {shard.index}: z=[{shard.z_start}, {shard.z_stop}), "
                f"shape={shard.local_shape}, gpu={shard.gpu_id}, origin_z={params.origin_offset_mm[0]:.8g} mm"
            )
        return lines

    def close(self) -> None:
        return None

    def _resolve_residency_mode(self, mode: str, require_strict: bool) -> str:
        normalized = str(mode or "auto").strip().lower()
        if not self.use_gpu:
            device_modes = {
                "device",
                "device_tigre",
                "device_tigre_streamed",
                "streamed_device_tigre",
                "device_tigre_resident",
                "resident_device_tigre",
                "full_device_tigre",
            }
            if normalized in device_modes or require_strict:
                raise DeviceTigreBackendUnavailable("device_tigre requires TIGRE GPU execution; use_gpu is disabled.")
            return "staged_tigre"
        if normalized in {"staged", "staged_tigre", "stock_tigre"}:
            if require_strict:
                raise DeviceTigreBackendUnavailable(
                    "V3 strict GPU residency was requested, but staged_tigre uses stock TIGRE NumPy wrappers."
                )
            return "staged_tigre"
        if normalized in {"device", "device_tigre", "device_tigre_streamed", "streamed_device_tigre"}:
            info = device_tigre_backend_info()
            if not info.available:
                raise DeviceTigreBackendUnavailable(info.message)
            return "device_tigre"
        if normalized in {"device_tigre_resident", "resident_device_tigre", "full_device_tigre"}:
            info = device_tigre_backend_info()
            if not info.available:
                raise DeviceTigreBackendUnavailable(info.message)
            return "device_tigre_resident"
        if normalized == "auto":
            info = device_tigre_backend_info()
            if info.available:
                return "device_tigre"
            if require_strict:
                raise DeviceTigreBackendUnavailable(
                    "V3 strict GPU residency was requested, but no device_tigre backend is available. "
                    f"{info.message}"
                )
            return "staged_tigre"
        raise ValueError(f"Unknown V3 residency mode: {mode}")

    def _forward_shard(self, volume, geo, angles: np.ndarray, output_device_id: int | None = None):
        if self.device_backend is not None:
            started = perf_counter()
            projections = self.device_backend.forward_shard(volume, geo, angles, output_device_id=output_device_id)
            self.timing.forward_calls += 1
            self.timing.forward_seconds += perf_counter() - started
            return projections
        import tigre

        started = perf_counter()
        volume = _to_numpy(volume)
        try:
            if self.gpuids is None:
                projections = tigre.Ax(volume, geo, np.ascontiguousarray(angles, dtype=np.float32))
            else:
                projections = tigre.Ax(volume, geo, np.ascontiguousarray(angles, dtype=np.float32), gpuids=self.gpuids)
        except TypeError:
            projections = tigre.Ax(volume, geo, np.ascontiguousarray(angles, dtype=np.float32))
        self.timing.forward_calls += 1
        self.timing.forward_seconds += perf_counter() - started
        return np.ascontiguousarray(projections, dtype=np.float32)

    def _backproject_shard(self, projections, geo, angles: np.ndarray, output_device_id: int | None = None):
        if self.device_backend is not None:
            started = perf_counter()
            volume = self.device_backend.backproject_shard(
                projections,
                geo,
                angles,
                output_device_id=output_device_id,
            )
            self.timing.backproject_calls += 1
            self.timing.backproject_seconds += perf_counter() - started
            return volume
        import tigre

        started = perf_counter()
        projections = np.ascontiguousarray(projections, dtype=np.float32)
        try:
            if self.gpuids is None:
                volume = tigre.Atb(
                    projections,
                    geo,
                    np.ascontiguousarray(angles, dtype=np.float32),
                    backprojection_type="matched",
                )
            else:
                volume = tigre.Atb(
                    projections,
                    geo,
                    np.ascontiguousarray(angles, dtype=np.float32),
                    backprojection_type="matched",
                    gpuids=self.gpuids,
                )
        except TypeError:
            volume = tigre.Atb(projections, geo, np.ascontiguousarray(angles, dtype=np.float32), "matched")
        self.timing.backproject_calls += 1
        self.timing.backproject_seconds += perf_counter() - started
        return np.ascontiguousarray(volume, dtype=np.float32)

    def _normalize_angle_indices(self, angle_indices: slice | Sequence[int]) -> np.ndarray:
        if isinstance(angle_indices, slice):
            start = 0 if angle_indices.start is None else int(angle_indices.start)
            stop = len(self.angles) if angle_indices.stop is None else int(angle_indices.stop)
            step = 1 if angle_indices.step is None else int(angle_indices.step)
            indices = np.arange(start, stop, step, dtype=np.int64)
        else:
            indices = np.asarray([int(index) for index in angle_indices], dtype=np.int64)
        if indices.size and (int(indices.min()) < 0 or int(indices.max()) >= len(self.angles)):
            raise IndexError(f"Angle batch contains indices outside [0, {len(self.angles)}).")
        return np.ascontiguousarray(indices, dtype=np.int64)

    def _log_batch(self, operation: str, batch_number: int, batch: np.ndarray) -> None:
        total_batches = max(1, int(np.ceil(len(self.angles) / max(1, int(self.projection_batch_size)))))
        if len(batch):
            self._log(
                f"V3 {operation} projection batch {batch_number}/{total_batches}: "
                f"views {int(batch[0])}-{int(batch[-1])} ({len(batch)} views)."
            )

    def _log(self, message: str) -> None:
        if self.logger is not None:
            self.logger(message)

    def _release_streamed_device_blocks(self) -> None:
        if not self._device_streamed or self.device_backend is None:
            return
        cp = self.device_backend.cp
        try:
            cp.cuda.runtime.deviceSynchronize()
        except Exception:
            pass
        try:
            cp.get_default_memory_pool().free_all_blocks()
        except Exception:
            pass
        try:
            cp.get_default_pinned_memory_pool().free_all_blocks()
        except Exception:
            pass


def _apply_projection_weights(
    residual,
    projection_weights: np.ndarray | None,
    *,
    squared: bool,
    indices: np.ndarray | None,
    xp=np,
):
    if projection_weights is None:
        return _ascontiguous_xp(residual, xp)
    weights = xp.asarray(projection_weights, dtype=_xp_float32(xp))
    if indices is not None and weights.ndim in {1, 3}:
        weights = weights[xp.asarray(indices, dtype=getattr(xp, "int64", np.int64))]
    if weights.ndim == 1:
        factors = weights[:, None, None]
    elif weights.ndim == 3:
        factors = weights
    else:
        raise ValueError(f"Projection weights must be 1-D or 3-D, got shape {weights.shape}.")
    if squared:
        factors = factors * factors
    return _ascontiguous_xp(residual * factors, xp)


def _batch_selector(indices: np.ndarray, xp):
    if xp is np:
        return indices
    return xp.asarray(indices, dtype=getattr(xp, "int64", np.int64))


def _projection_batch(projections, indices: np.ndarray, xp):
    return projections[_batch_selector(indices, xp)]


def _ascontiguous_xp(array, xp):
    if xp is np:
        return np.ascontiguousarray(array, dtype=np.float32)
    return xp.ascontiguousarray(array, dtype=xp.float32)


def _xp_float32(xp):
    return getattr(xp, "float32", np.float32)


def _scalar_to_float(value) -> float:
    get = getattr(value, "get", None)
    if callable(get):
        value = get()
    return float(value)


def _sum_squared(array, xp) -> float:
    value = xp.sum(array.astype(getattr(xp, "float64", np.float64), copy=False) ** 2)
    return _scalar_to_float(value)


def _dot_arrays(left, right, xp) -> float:
    value = xp.sum(left.astype(getattr(xp, "float64", np.float64), copy=False) * right.astype(getattr(xp, "float64", np.float64), copy=False))
    return _scalar_to_float(value)


def _to_numpy(array) -> np.ndarray:
    get = getattr(array, "get", None)
    if callable(get):
        array = get()
    return np.ascontiguousarray(np.asarray(array), dtype=np.float32)
