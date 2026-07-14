from __future__ import annotations

from dataclasses import dataclass
import os
from time import perf_counter
from typing import Any, Callable, Sequence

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
from .v3_residency import (
    DeviceBufferPool,
    HybridResidencyManager,
    V3HybridExecutionPlan,
    V3ResidencyPlanError,
    apply_projection_weights_gpu,
    normalize_v3_residency_mode,
    plan_v3_hybrid_residency,
)
from .zshard_geometry import VolumeShard, shard_geometry_params, validate_shard_covering


@dataclass
class ZShardedOperatorTiming:
    forward_calls: int = 0
    backproject_calls: int = 0
    forward_seconds: float = 0.0
    backproject_seconds: float = 0.0
    h2d_volume_gib: float = 0.0
    d2h_volume_gib: float = 0.0
    h2d_projection_gib: float = 0.0
    d2h_projection_gib: float = 0.0
    device_cache_hits: int = 0
    device_cache_misses: int = 0
    buffer_reuses: int = 0
    buffer_allocations: int = 0
    pool_trims: int = 0


@dataclass
class _OperatorPlanConfig:
    require_strict_gpu_residency: bool = False
    gmres_restart: int = 12
    vram_safety_fraction: float = 0.80
    min_free_vram_gb: float = 2.0
    reserve_vram_gb: float = 1.5
    projection_residency: str = "auto"
    vector_cache_policy: str = "auto"
    shard_group_slices: int | str = "auto"
    projection_window_views: int | str = "auto"
    prefer_full_projection_stack_on_gpu: bool = True
    prefer_full_current_vector_cache: bool = True
    require_full_solver_residency: bool = False
    store_full_projection_stack_on_gpu: bool = False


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
        config: Any | None = None,
        hybrid_plan: V3HybridExecutionPlan | None = None,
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
        self.gpuids = None
        self.projection_batch_size = max(1, int(projection_batch_size))
        self.logger = logger
        self.cancel_check = cancel_check
        self.timing = ZShardedOperatorTiming()
        self.device_backend: DeviceTigreBackend | None = None
        self._device_streamed = False
        self._device_hybrid = False
        self.xp = np
        self.projection_device_id: int | None = self.gpu_ids[0] if self.gpu_ids else None
        self.config = config
        native_info = device_tigre_backend_info() if self.use_gpu else None
        self.hybrid_plan = hybrid_plan or plan_v3_hybrid_residency(
            tuple(params.volume_voxels),
            tuple(params.detector_pixels),
            len(self.angles),
            projection_batch_size=self.projection_batch_size,
            shard_count=len(self.volume_shards),
            gpu_ids=self.gpu_ids,
            residency_mode=residency_mode,
            gmres_restart=int(getattr(config, "gmres_restart", 12)),
            config=config or _OperatorPlanConfig(require_strict_gpu_residency=require_strict_gpu_residency),
            native_bridge_available=bool(native_info.available) if native_info is not None else False,
        )
        try:
            self.hybrid_plan.raise_if_unavailable_or_forbidden()
        except V3ResidencyPlanError as exc:
            if native_info is not None and not native_info.available:
                raise DeviceTigreBackendUnavailable(f"{exc} {native_info.message}") from exc
            raise DeviceTigreBackendUnavailable(str(exc)) from exc
        if self.hybrid_plan.legacy_residency_note:
            self._log(self.hybrid_plan.legacy_residency_note)
        self.residency_mode = self.hybrid_plan.effective_mode
        self.gpuids = make_tigre_gpuids(self.gpu_ids, self.use_gpu)
        if self.residency_mode == "staged_tigre":
            available, message = tigre_available()
            if not available:
                raise RuntimeError(f"TIGRE import failed for V3 staged_tigre mode: {message}")
        elif self.residency_mode in {"device_tigre_streamed", "device_tigre_hybrid", "device_tigre_resident"}:
            self.device_backend = DeviceTigreBackend(self.gpuids, logger=logger)
            if self.residency_mode == "device_tigre_resident":
                self.xp = self.device_backend.cp
            elif self.residency_mode == "device_tigre_hybrid":
                self._device_hybrid = True
            else:
                self._device_streamed = True
        self.buffer_pool: DeviceBufferPool | None = None
        self.residency_manager: HybridResidencyManager | None = None
        self._prepared_angle_batches: dict[tuple[int, int, int], tuple[Any, np.ndarray, Any]] = {}
        self._projection_data_cache: dict[int, Any] = {}
        self._low_headroom_logged: set[int] = set()
        if self.device_backend is not None and self.residency_mode in {"device_tigre_streamed", "device_tigre_hybrid"}:
            budgets = {info.gpu_id: info.usable_gib for info in self.hybrid_plan.device_infos}
            self.buffer_pool = DeviceBufferPool(self.device_backend.cp, budgets, logger=logger)
            if self._device_hybrid:
                self.residency_manager = HybridResidencyManager(
                    self.device_backend.cp,
                    self.hybrid_plan,
                    self.buffer_pool,
                    logger=logger,
                )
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
        if self.device_backend is None or self._device_streamed or self._device_hybrid:
            return np.ascontiguousarray(projections, dtype=np.float32)
        return self.device_backend.as_projection_array(projections, output_device_id=self.projection_device_id)

    def forward_sum(self, x_sharded: ShardedVolume, angle_indices: slice | Sequence[int]):
        indices = self._normalize_angle_indices(angle_indices)
        if self._device_hybrid:
            y_dev = self._hybrid_forward_projection(x_sharded, indices)
            out = _to_numpy(y_dev)
            self._release_hybrid_array(y_dev, tag="forward_sum")
            self._trim_device_pool_phase()
            self._clear_hybrid_caches()
            return out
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
                if self.buffer_pool is not None:
                    projections = self.buffer_pool.empty((len(indices), int(rows), int(cols)), cp.float32, self.projection_device_id, tag="streamed_forward")
                    started = perf_counter()
                    self.device_backend.forward_shard_into(
                        array,
                        geo,
                        self.angles[indices],
                        projections,
                        output_device_id=self.projection_device_id,
                    )
                    self.timing.forward_calls += 1
                    self.timing.forward_seconds += perf_counter() - started
                else:
                    projections = self._forward_shard(
                    array,
                    geo,
                    self.angles[indices],
                    output_device_id=self.projection_device_id,
                    )
                out_gpu += projections
                if self.buffer_pool is not None:
                    self.buffer_pool.release(projections, tag="streamed_forward")
                else:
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
        if self._device_hybrid:
            result = out if out is not None else self.zeros_sharded_volume()
            if not accumulate:
                result.fill(0.0)
            cp = self._require_cupy()
            with xp_device(cp, self.projection_device_id):
                y_dev = cp.ascontiguousarray(cp.asarray(y_batch, dtype=cp.float32))
            self.timing.h2d_projection_gib += np.asarray(y_batch).nbytes / 1024.0**3
            self._hybrid_backproject_projection(y_dev, indices, result, accumulate=True)
            self._release_hybrid_array(y_dev, tag="backproject_to_shards")
            self._trim_device_pool_phase()
            return result
        if self._device_streamed and self.device_backend is not None:
            projections = self.device_backend.as_projection_array(y_batch, output_device_id=self.projection_device_id)
            self.timing.h2d_projection_gib += np.asarray(y_batch).nbytes / 1024.0**3
        else:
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
            output_device_id = self.volume_shards[shard_index].gpu_id
            if self._device_streamed and self.buffer_pool is not None and self.device_backend is not None:
                cp = self.device_backend.cp
                out_dev = self.buffer_pool.empty(self.volume_shards[shard_index].local_shape, cp.float32, output_device_id, tag="streamed_backproject")
                started = perf_counter()
                self.device_backend.backproject_shard_into(
                    projections,
                    geo,
                    self.angles[indices],
                    out_dev,
                    output_device_id=output_device_id,
                )
                self.timing.backproject_calls += 1
                self.timing.backproject_seconds += perf_counter() - started
                backprojected = out_dev
            else:
                backprojected = self._backproject_shard(
                    projections,
                    geo,
                    self.angles[indices],
                    output_device_id=output_device_id,
                )
            if self._device_streamed:
                backprojected = _to_numpy(backprojected)
                self._release_streamed_device_blocks()
                if self.buffer_pool is not None and "out_dev" in locals():
                    self.buffer_pool.release(out_dev, tag="streamed_backproject")
            result.shards[shard_index][...] += backprojected
        return result

    def data_gradient(
        self,
        x_sharded: ShardedVolume,
        b: np.ndarray,
        projection_weights: np.ndarray | None = None,
    ) -> ShardedVolume:
        if self._device_hybrid:
            return self._data_gradient_hybrid(x_sharded, b, projection_weights)
        gradient = self.zeros_sharded_volume()
        projections = self.prepare_projection_data(b)
        for batch_number, batch in enumerate(self.iter_angle_batches(), start=1):
            self._log_batch("data gradient", batch_number, batch)
            residual = self.forward_sum(x_sharded, batch) - _projection_batch(projections, batch, self.xp)
            residual = _apply_projection_weights(residual, projection_weights, squared=True, indices=batch, xp=self.xp)
            self.backproject_to_shards(residual, batch, accumulate=True, out=gradient)
        return gradient

    def normal(self, v_sharded: ShardedVolume, projection_weights: np.ndarray | None = None) -> ShardedVolume:
        if self._device_hybrid:
            return self._normal_hybrid(v_sharded, projection_weights)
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
        if self._device_hybrid:
            return self._data_residual_squared_hybrid(x_sharded, b, projection_weights)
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
        if self._device_hybrid:
            return self._precompute_btb_rhs_hybrid(b, projection_weights)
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
            f"Requested residency mode: {self.hybrid_plan.requested_mode}",
            f"Effective residency mode: {self.residency_mode}",
            f"Execution strategy: {self.hybrid_plan.execution_strategy}",
            f"Projection shape views/rows/cols: {self.projection_shape}",
            f"Global volume shape z/y/x: {self.volume_shape}",
            f"Projection batch size: {self.projection_batch_size}",
            f"Projection window views: {self.hybrid_plan.projection_window_views}",
            f"Shard count: {len(self.volume_shards)}",
            f"Shard group slices/count: {self.hybrid_plan.shard_group_slices} / {self.hybrid_plan.shard_group_count}",
            f"Selected TIGRE GPUs: {', '.join(str(value) for value in self.gpu_ids) if self.gpu_ids else 'default'}",
            "Global coupling: forward projections are summed across all z-shards before backprojection.",
            f"Projection residency: {self.hybrid_plan.projection_residency}",
            f"Vector cache policy: {self.hybrid_plan.vector_cache_policy}",
            f"Full current vector cached: {'yes' if self.hybrid_plan.full_current_vector_cached else 'no'}",
            f"Memory status: {self.hybrid_plan.status}",
            f"Memory reason: {self.hybrid_plan.reason}",
        ]
        if self.residency_mode == "device_tigre_streamed":
            lines.append("Device TIGRE residency: streamed legacy mode; one z-shard is copied to GPU per native Ax/Atb call.")
        elif self.residency_mode == "device_tigre_hybrid":
            lines.append("Device TIGRE residency: hybrid; solver state is host canonical and TIGRE working buffers are CuPy-resident per plan.")
        elif self.residency_mode == "device_tigre_resident":
            lines.append("Device TIGRE residency: full; all solver shards remain as CuPy arrays on selected GPUs.")
        if len(self.gpu_ids) > 1 and self.residency_mode == "device_tigre_hybrid":
            lines.append("Multi-GPU hybrid behavior: explicit shard ownership with host-mediated projection reduction/copy when needed.")
        if self.buffer_pool is not None:
            lines.extend(self.buffer_pool.report_lines())
        lines.extend(f"Warning: {warning}" for warning in self.hybrid_plan.warnings)
        lines.extend(f"Recommendation: {item}" for item in self.hybrid_plan.recommendations)
        for shard in self.volume_shards:
            params = self.shard_params[shard.index]
            lines.append(
                f"Shard {shard.index}: z=[{shard.z_start}, {shard.z_stop}), "
                f"shape={shard.local_shape}, gpu={shard.gpu_id}, origin_z={params.origin_offset_mm[0]:.8g} mm"
            )
        return lines

    def close(self) -> None:
        self._clear_hybrid_caches()
        if self.buffer_pool is not None:
            self.buffer_pool.trim_if_needed(force=True)
            self._sync_pool_timing()
        return None

    def _normal_hybrid(
        self,
        v_sharded: ShardedVolume,
        projection_weights: np.ndarray | None = None,
    ) -> ShardedVolume:
        out = self.zeros_sharded_volume()
        try:
            for window_number, window in enumerate(self._iter_projection_windows(), start=1):
                self._log(
                    f"V3 hybrid normal projection window {window_number}: "
                    f"views {int(window[0])}-{int(window[-1])} ({len(window)} views)."
                )
                y_dev = self._hybrid_forward_projection(v_sharded, window)
                apply_projection_weights_gpu(
                    y_dev,
                    projection_weights,
                    squared=True,
                    indices_or_window=window,
                    cp=self._require_cupy(),
                )
                self._hybrid_backproject_projection(y_dev, window, out, accumulate=True, sync_to_host=False)
                self._release_hybrid_array(y_dev, tag="normal_window")
            for shard_index, (array, shard) in enumerate(zip(out.shards, self.volume_shards)):
                owner_gpu = self._owner_gpu_id(shard)
                out_dev = self._ensure_hybrid_shard_device(array, shard, owner_gpu)
                self._copy_hybrid_shard_to_host(out_dev, array, accumulate=False)
        finally:
            self._trim_device_pool_phase()
            self._clear_hybrid_caches()
        return out

    def _precompute_btb_rhs_hybrid(
        self,
        b: np.ndarray,
        projection_weights: np.ndarray | None = None,
    ) -> ShardedVolume:
        rhs = self.zeros_sharded_volume()
        cp = self._require_cupy()
        b_host = np.ascontiguousarray(b, dtype=np.float32)
        if tuple(b_host.shape) != self.projection_shape:
            raise ValueError(f"Projection stack shape {b_host.shape} does not match {self.projection_shape}.")
        try:
            for window_number, window in enumerate(self._iter_projection_windows(), start=1):
                self._log(
                    f"V3 hybrid B W^2 b RHS projection window {window_number}: "
                    f"views {int(window[0])}-{int(window[-1])} ({len(window)} views)."
                )
                with xp_device(cp, self.projection_device_id):
                    y_dev = cp.ascontiguousarray(cp.asarray(b_host[window], dtype=cp.float32))
                self.timing.h2d_projection_gib += b_host[window].nbytes / 1024.0**3
                apply_projection_weights_gpu(y_dev, projection_weights, squared=True, indices_or_window=window, cp=cp)
                self._hybrid_backproject_projection(y_dev, window, rhs, accumulate=True, sync_to_host=False)
                self._release_hybrid_array(y_dev, tag="rhs_window")
            for shard_index, (array, shard) in enumerate(zip(rhs.shards, self.volume_shards)):
                owner_gpu = self._owner_gpu_id(shard)
                out_dev = self._ensure_hybrid_shard_device(array, shard, owner_gpu)
                self._copy_hybrid_shard_to_host(out_dev, array, accumulate=False)
        finally:
            self._trim_device_pool_phase()
            self._clear_hybrid_caches()
        return rhs

    def _data_gradient_hybrid(
        self,
        x_sharded: ShardedVolume,
        b: np.ndarray,
        projection_weights: np.ndarray | None = None,
    ) -> ShardedVolume:
        gradient = self.zeros_sharded_volume()
        cp = self._require_cupy()
        b_host = np.ascontiguousarray(b, dtype=np.float32)
        if tuple(b_host.shape) != self.projection_shape:
            raise ValueError(f"Projection stack shape {b_host.shape} does not match {self.projection_shape}.")
        try:
            for window_number, window in enumerate(self._iter_projection_windows(), start=1):
                self._log(
                    f"V3 hybrid data gradient projection window {window_number}: "
                    f"views {int(window[0])}-{int(window[-1])} ({len(window)} views)."
                )
                residual_dev = self._hybrid_forward_projection(x_sharded, window)
                with xp_device(cp, self.projection_device_id):
                    b_dev = cp.asarray(b_host[window], dtype=cp.float32)
                self.timing.h2d_projection_gib += b_host[window].nbytes / 1024.0**3
                with xp_device(cp, self.projection_device_id):
                    residual_dev -= b_dev
                apply_projection_weights_gpu(residual_dev, projection_weights, squared=True, indices_or_window=window, cp=cp)
                self._hybrid_backproject_projection(residual_dev, window, gradient, accumulate=True, sync_to_host=False)
                self._release_hybrid_array(residual_dev, tag="data_gradient_window")
            for shard_index, (array, shard) in enumerate(zip(gradient.shards, self.volume_shards)):
                owner_gpu = self._owner_gpu_id(shard)
                out_dev = self._ensure_hybrid_shard_device(array, shard, owner_gpu)
                self._copy_hybrid_shard_to_host(out_dev, array, accumulate=False)
        finally:
            self._trim_device_pool_phase()
            self._clear_hybrid_caches()
        return gradient

    def _data_residual_squared_hybrid(
        self,
        x_sharded: ShardedVolume,
        b: np.ndarray,
        projection_weights: np.ndarray | None = None,
    ) -> float:
        cp = self._require_cupy()
        b_host = np.ascontiguousarray(b, dtype=np.float32)
        if tuple(b_host.shape) != self.projection_shape:
            raise ValueError(f"Projection stack shape {b_host.shape} does not match {self.projection_shape}.")
        total = 0.0
        try:
            for window_number, window in enumerate(self._iter_projection_windows(), start=1):
                self._log(
                    f"V3 hybrid residual metric projection window {window_number}: "
                    f"views {int(window[0])}-{int(window[-1])} ({len(window)} views)."
                )
                residual_dev = self._hybrid_forward_projection(x_sharded, window)
                with xp_device(cp, self.projection_device_id):
                    b_dev = cp.asarray(b_host[window], dtype=cp.float32)
                self.timing.h2d_projection_gib += b_host[window].nbytes / 1024.0**3
                with xp_device(cp, self.projection_device_id):
                    residual_dev -= b_dev
                apply_projection_weights_gpu(residual_dev, projection_weights, squared=False, indices_or_window=window, cp=cp)
                with xp_device(cp, self.projection_device_id):
                    value = cp.sum(residual_dev.astype(cp.float64, copy=False) ** 2)
                total += _scalar_to_float(value)
                self._release_hybrid_array(residual_dev, tag="residual_window")
        finally:
            self._trim_device_pool_phase()
            self._clear_hybrid_caches()
        return float(total)

    def _hybrid_forward_projection(self, x_sharded: ShardedVolume, indices: np.ndarray):
        if self.device_backend is None or self.buffer_pool is None:
            raise DeviceTigreBackendUnavailable("device_tigre_hybrid requires the native device backend.")
        cp = self.device_backend.cp
        rows, cols = self.params.detector_pixels
        with xp_device(cp, self.projection_device_id):
            y_dev = self.buffer_pool.zeros((len(indices), int(rows), int(cols)), cp.float32, self.projection_device_id, tag="hybrid_projection_accumulator")
        local_offsets = {int(angle_index): local for local, angle_index in enumerate(indices)}
        for shard_index, (array, geo, shard) in enumerate(zip(x_sharded.shards, self._geometries, self.volume_shards)):
            raise_if_cancelled(self.cancel_check, "V3 hybrid z-sharded TIGRE forward projection cancelled.")
            owner_gpu = self._owner_gpu_id(shard)
            self._log(
                f"V3 hybrid forward shard {shard_index + 1}/{len(self.volume_shards)} on GPU {owner_gpu}: "
                f"{len(indices)} views."
            )
            x_dev = self._ensure_hybrid_shard_device(array, shard, owner_gpu)
            for batch in self._iter_batches_inside(indices):
                local = np.asarray([local_offsets[int(index)] for index in batch], dtype=np.int64)
                tmp = self.buffer_pool.empty((len(batch), int(rows), int(cols)), cp.float32, owner_gpu, tag="hybrid_forward_tmp")
                self._ensure_native_tigre_headroom(owner_gpu)
                started = perf_counter()
                self.device_backend.forward_shard_into(
                    x_dev,
                    geo,
                    self.angles[batch],
                    tmp,
                    output_device_id=owner_gpu,
                )
                self.timing.forward_calls += 1
                self.timing.forward_seconds += perf_counter() - started
                tmp_on_projection_gpu = self._device_array_on_gpu(tmp, owner_gpu, self.projection_device_id)
                with xp_device(cp, self.projection_device_id):
                    y_dev[cp.asarray(local, dtype=cp.int64)] += tmp_on_projection_gpu
                if tmp_on_projection_gpu is not tmp:
                    self._release_hybrid_array(tmp_on_projection_gpu, tag="hybrid_forward_peer_copy")
                self.buffer_pool.release(tmp, tag="hybrid_forward_tmp")
        return y_dev

    def _hybrid_backproject_projection(
        self,
        y_dev,
        indices: np.ndarray,
        out: ShardedVolume,
        *,
        accumulate: bool,
        sync_to_host: bool = True,
    ) -> None:
        if self.device_backend is None or self.buffer_pool is None:
            raise DeviceTigreBackendUnavailable("device_tigre_hybrid requires the native device backend.")
        cp = self.device_backend.cp
        if not accumulate and sync_to_host:
            out.fill(0.0)
        local_offsets = {int(angle_index): local for local, angle_index in enumerate(indices)}
        for shard_index, (geo, shard) in enumerate(zip(self._geometries, self.volume_shards)):
            raise_if_cancelled(self.cancel_check, "V3 hybrid z-sharded TIGRE backprojection cancelled.")
            owner_gpu = self._owner_gpu_id(shard)
            self._log(
                f"V3 hybrid backproject shard {shard_index + 1}/{len(self.volume_shards)} on GPU {owner_gpu}: "
                f"{len(indices)} views."
            )
            if sync_to_host:
                out_dev = self.buffer_pool.zeros(shard.local_shape, cp.float32, owner_gpu, tag="hybrid_backproject_accumulator")
            else:
                out_dev = self._ensure_hybrid_shard_device(out.shards[shard_index], shard, owner_gpu)
            for batch in self._iter_batches_inside(indices):
                local = np.asarray([local_offsets[int(index)] for index in batch], dtype=np.int64)
                with xp_device(cp, self.projection_device_id):
                    y_batch = cp.ascontiguousarray(y_dev[cp.asarray(local, dtype=cp.int64)])
                y_batch = self._device_array_on_gpu(y_batch, self.projection_device_id, owner_gpu)
                tmp = self.buffer_pool.empty(shard.local_shape, cp.float32, owner_gpu, tag="hybrid_backproject_tmp")
                self._ensure_native_tigre_headroom(owner_gpu)
                started = perf_counter()
                self.device_backend.backproject_shard_into(
                    y_batch,
                    geo,
                    self.angles[batch],
                    tmp,
                    output_device_id=owner_gpu,
                )
                self.timing.backproject_calls += 1
                self.timing.backproject_seconds += perf_counter() - started
                with xp_device(cp, owner_gpu):
                    out_dev += tmp
                self.buffer_pool.release(tmp, tag="hybrid_backproject_tmp")
                self._release_hybrid_array(y_batch, tag="hybrid_backproject_projection_batch")
            if sync_to_host:
                self._copy_hybrid_shard_to_host(out_dev, out.shards[shard_index], accumulate=True)
                self.buffer_pool.release(out_dev, tag="hybrid_backproject_accumulator")

    def _iter_projection_windows(self) -> list[np.ndarray]:
        window = max(1, int(getattr(self.hybrid_plan, "projection_window_views", self.projection_batch_size)))
        indices = np.arange(len(self.angles), dtype=np.int64)
        return [
            np.ascontiguousarray(indices[start : start + window], dtype=np.int64)
            for start in range(0, len(indices), window)
        ]

    def _iter_batches_inside(self, indices: np.ndarray) -> list[np.ndarray]:
        batch_size = max(1, int(self.projection_batch_size))
        return [
            np.ascontiguousarray(indices[start : start + batch_size], dtype=np.int64)
            for start in range(0, len(indices), batch_size)
        ]

    def _ensure_hybrid_shard_device(self, array, shard: VolumeShard, owner_gpu: int | None):
        if self.residency_manager is None:
            raise DeviceTigreBackendUnavailable("device_tigre_hybrid requires a residency manager.")
        result = self.residency_manager.ensure_shard_device(np.asarray(array, dtype=np.float32), shard, owner_gpu_id=owner_gpu)
        self.timing.device_cache_hits = self.residency_manager.cache_hits
        self.timing.device_cache_misses = self.residency_manager.cache_misses
        self.timing.h2d_volume_gib = self.residency_manager.h2d_volume_gib
        return result

    def _copy_hybrid_shard_to_host(self, device_array, host_array, *, accumulate: bool) -> None:
        if self.residency_manager is None:
            host = _to_numpy(device_array)
            if accumulate:
                host_array[...] += host
            else:
                host_array[...] = host
            self.timing.d2h_volume_gib += host_array.nbytes / 1024.0**3
            return
        self.residency_manager.copy_shard_to_host(device_array, host_array, accumulate=accumulate)
        self.timing.d2h_volume_gib = self.residency_manager.d2h_volume_gib

    def _owner_gpu_id(self, shard: VolumeShard) -> int | None:
        if shard.gpu_id is not None:
            return int(shard.gpu_id)
        if self.gpu_ids:
            return int(self.gpu_ids[int(shard.index) % len(self.gpu_ids)])
        return self.projection_device_id

    def _device_array_on_gpu(self, array, source_gpu: int | None, target_gpu: int | None):
        cp = self._require_cupy()
        if cp is np:
            return array
        if target_gpu is None or source_gpu == target_gpu or _array_device_id(array) == target_gpu:
            return array
        host = cp.asnumpy(array)
        self.timing.d2h_projection_gib += host.nbytes / 1024.0**3
        with xp_device(cp, target_gpu):
            copied = cp.ascontiguousarray(cp.asarray(host, dtype=cp.float32))
        self.timing.h2d_projection_gib += host.nbytes / 1024.0**3
        return copied

    def _release_hybrid_array(self, array, *, tag: str) -> None:
        if array is None:
            return
        if self.buffer_pool is not None:
            self.buffer_pool.release(array, tag=tag)

    def _clear_hybrid_caches(self) -> None:
        if self.residency_manager is not None:
            self.residency_manager.clear()
            self.timing.device_cache_hits = self.residency_manager.cache_hits
            self.timing.device_cache_misses = self.residency_manager.cache_misses
            self.timing.h2d_volume_gib = self.residency_manager.h2d_volume_gib
            self.timing.d2h_volume_gib = self.residency_manager.d2h_volume_gib

    def _trim_device_pool_phase(self) -> None:
        if self.buffer_pool is None:
            return
        trim = bool(getattr(self.config, "trim_memory_pool_at_phase_boundaries", True))
        if trim:
            # Drop cached device buffers between solver phases so native TIGRE sees
            # the real amount of free VRAM instead of CuPy-held caches.
            self.buffer_pool.trim_if_needed(force=True)
        self._sync_pool_timing()

    def _ensure_native_tigre_headroom(self, gpu_id: int | None) -> None:
        if gpu_id is None or self.device_backend is None:
            return
        cp = self.device_backend.cp
        runtime = getattr(getattr(cp, "cuda", None), "runtime", None)
        release_pools = getattr(self.device_backend, "release_cuda_memory_pools", None)
        if cp is np or runtime is None or not hasattr(runtime, "memGetInfo") or not callable(release_pools):
            return
        threshold = _native_pool_flush_fraction()
        if threshold <= 0.0:
            return
        with xp_device(cp, gpu_id):
            free_before, total_before = runtime.memGetInfo()
        if total_before <= 0:
            return
        free_fraction_before = float(free_before) / float(total_before)
        if free_fraction_before >= threshold:
            return
        if self.buffer_pool is not None:
            self.buffer_pool.trim_if_needed(gpu_id, force=True)
        release_pools((gpu_id,))
        with xp_device(cp, gpu_id):
            free_after, total_after = runtime.memGetInfo()
        free_before_gib = float(free_before) / 1024.0**3
        free_after_gib = float(free_after) / 1024.0**3
        total_gib = float(total_after) / 1024.0**3
        if free_after > free_before:
            self._log(
                f"V3 released cached GPU memory on GPU {gpu_id} before native TIGRE call: "
                f"{free_before_gib:.2f} -> {free_after_gib:.2f} GiB free."
            )
            return
        if gpu_id not in self._low_headroom_logged:
            self._log(
                f"Warning: GPU {gpu_id} still has only {free_after_gib:.2f}/{total_gib:.2f} GiB free "
                "before a native TIGRE call after cache release. The active working set may be too large."
            )
            self._low_headroom_logged.add(gpu_id)

    def _sync_pool_timing(self) -> None:
        if self.buffer_pool is None:
            return
        self.timing.buffer_reuses = self.buffer_pool.buffer_reuses
        self.timing.buffer_allocations = self.buffer_pool.buffer_allocations
        self.timing.pool_trims = self.buffer_pool.pool_trims

    def _require_cupy(self):
        if self.device_backend is None:
            raise DeviceTigreBackendUnavailable("Native device TIGRE backend is not configured.")
        return self.device_backend.cp

    def _resolve_residency_mode(self, mode: str, require_strict: bool) -> str:
        normalized = normalize_v3_residency_mode(mode)
        if not self.use_gpu:
            if normalized in {"device_tigre_hybrid", "device_tigre_streamed", "device_tigre_resident"} or require_strict:
                raise DeviceTigreBackendUnavailable("device_tigre requires TIGRE GPU execution; use_gpu is disabled.")
            return "staged_tigre"
        if normalized == "staged_tigre":
            if require_strict:
                raise DeviceTigreBackendUnavailable(
                    "V3 strict GPU residency was requested, but staged_tigre uses stock TIGRE NumPy wrappers."
                )
            return "staged_tigre"
        if normalized in {"device_tigre_hybrid", "device_tigre_streamed"}:
            info = device_tigre_backend_info()
            if not info.available:
                raise DeviceTigreBackendUnavailable(info.message)
            return normalized
        if normalized == "device_tigre_resident":
            info = device_tigre_backend_info()
            if not info.available:
                raise DeviceTigreBackendUnavailable(info.message)
            return "device_tigre_resident"
        if normalized == "auto":
            info = device_tigre_backend_info()
            if info.available:
                return "device_tigre_hybrid"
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
        if not bool(getattr(self.config, "free_memory_pool_each_shard", False)):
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


def _array_device_id(array) -> int | None:
    device = getattr(array, "device", None)
    if device is None:
        return None
    return getattr(device, "id", None)


def _native_pool_flush_fraction() -> float:
    raw = os.environ.get("TOMOANCHOR_TIGRE_POOL_FLUSH_FREE_FRACTION", "").strip()
    if not raw:
        return 0.55
    try:
        value = float(raw)
    except ValueError:
        return 0.55
    return max(0.0, min(0.95, value))
