from __future__ import annotations

import math
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .memory_utils import GPUMemoryInfo, SystemMemoryInfo, query_all_nvidia_gpu_memory, query_system_memory
from .sharded_array import xp_device


_GIB = 1024.0**3
_DTYPE_BYTES = {
    "float16": 2,
    "fp16": 2,
    "half": 2,
    "float32": 4,
    "fp32": 4,
    "single": 4,
    "float64": 8,
}
_STREAMED_ALIASES = {"device_tigre_streamed", "streamed_device_tigre", "legacy_device_tigre", "one_shard_streamed"}
_HYBRID_ALIASES = {"device", "device_tigre", "device_tigre_hybrid", "hybrid_device_tigre"}
_RESIDENT_ALIASES = {"device_tigre_resident", "resident_device_tigre", "full_device_tigre"}
_STAGED_ALIASES = {"staged", "staged_tigre", "stock_tigre"}


class V3ResidencyPlanError(RuntimeError):
    pass


@dataclass(frozen=True)
class V3DeviceMemoryInfo:
    gpu_id: int
    name: str
    total_gib: float
    free_gib: float
    usable_gib: float
    safety_fraction: float
    reserve_gib: float
    min_free_gib: float


@dataclass(frozen=True)
class V3TransferEstimate:
    streamed_h2d_gib_per_normal: float
    streamed_d2h_gib_per_normal: float
    hybrid_h2d_gib_per_normal: float
    hybrid_d2h_gib_per_normal: float
    projection_h2d_gib_per_normal: float
    notes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "streamed_h2d_gib_per_normal": float(self.streamed_h2d_gib_per_normal),
            "streamed_d2h_gib_per_normal": float(self.streamed_d2h_gib_per_normal),
            "hybrid_h2d_gib_per_normal": float(self.hybrid_h2d_gib_per_normal),
            "hybrid_d2h_gib_per_normal": float(self.hybrid_d2h_gib_per_normal),
            "projection_h2d_gib_per_normal": float(self.projection_h2d_gib_per_normal),
            "notes": list(self.notes),
        }


@dataclass(frozen=True)
class V3HybridExecutionPlan:
    requested_mode: str
    effective_mode: str
    execution_strategy: str
    status: str
    reason: str
    volume_shape: tuple[int, int, int]
    detector_shape: tuple[int, int]
    projection_count: int
    projection_batch_size: int
    projection_window_views: int
    shard_count: int
    shard_group_slices: int
    shard_group_count: int
    gpu_count: int
    device_infos: tuple[V3DeviceMemoryInfo, ...]
    one_volume_gib: float
    one_shard_gib: float
    full_projection_stack_gib: float
    projection_window_gib: float
    host_solver_state_gib: float
    full_resident_solver_per_gpu_gib: float
    hybrid_full_vector_per_gpu_gib: float
    hybrid_shard_group_per_gpu_gib: float
    estimated_tigre_scratch_gib: float
    projection_residency: str
    vector_cache_policy: str
    full_current_vector_cached: bool
    recommendations: tuple[str, ...]
    warnings: tuple[str, ...]
    transfer_estimate: V3TransferEstimate
    volume_state_factor: float
    projection_batch_gib: float
    host_memory: Mapping[str, float] | None = None
    recommended_shard_count: int = 1
    legacy_residency_note: str = ""

    @property
    def residency_mode(self) -> str:
        return self.effective_mode

    @property
    def gmres_restart(self) -> int:
        return max(1, int(round(self.volume_state_factor - 15.0)))

    @property
    def host_volume_state_gb(self) -> float:
        if self.effective_mode == "device_tigre_resident":
            return 0.0
        return float(self.host_solver_state_gib)

    @property
    def per_gpu_volume_state_gb(self) -> float:
        if self.effective_mode == "device_tigre_resident":
            return float(self.full_resident_solver_per_gpu_gib)
        if self.execution_strategy == "hybrid_full_current_vector":
            return float(self.hybrid_full_vector_per_gpu_gib)
        if self.execution_strategy == "hybrid_shard_group":
            return float(self.hybrid_shard_group_per_gpu_gib)
        return float(self.one_shard_gib)

    @property
    def projection_batch_gb(self) -> float:
        return float(self.projection_batch_gib)

    @property
    def full_projection_stack_gb(self) -> float:
        return float(self.full_projection_stack_gib)

    @property
    def estimated_tigre_scratch_gb(self) -> float:
        return float(self.estimated_tigre_scratch_gib)

    def report_lines(self) -> list[str]:
        shards_per_gpu = math.ceil(self.shard_count / float(max(1, self.gpu_count)))
        lines = [
            "TomoAnchor V3 hybrid TIGRE residency memory plan",
            "------------------------------------------------",
            f"Requested residency mode: {self.requested_mode}",
            f"Effective V3 residency: {self.effective_mode}",
            f"Execution strategy: {self.execution_strategy}",
            f"Plan status: {self.status}",
            f"Reason: {self.reason}",
            f"Volume shape z/y/x: {self.volume_shape[0]} x {self.volume_shape[1]} x {self.volume_shape[2]}",
            f"Detector rows/cols: {self.detector_shape[0]} x {self.detector_shape[1]}",
            f"Projection views: {self.projection_count}",
            f"Projection batch size: {self.projection_batch_size}",
            f"Projection window views: {self.projection_window_views}",
            f"Shard count: {self.shard_count}",
            f"Shards per GPU: {shards_per_gpu}",
            f"Shard group slices/count: {self.shard_group_slices} / {self.shard_group_count}",
            f"GPU count: {self.gpu_count}",
            f"One full float32 volume: {self.one_volume_gib:.2f} GiB",
            f"One z-shard float32 volume: {self.one_shard_gib:.2f} GiB",
            f"ADMM-GMRES volume-state factor: {self.volume_state_factor:.2f}",
            f"Estimated host solver state: {self.host_solver_state_gib:.2f} GiB",
            f"Estimated per-GPU full resident solver state: {self.full_resident_solver_per_gpu_gib:.2f} GiB",
            f"Estimated per-GPU hybrid full-current-vector working set: {self.hybrid_full_vector_per_gpu_gib:.2f} GiB",
            f"Estimated per-GPU hybrid shard-group working set: {self.hybrid_shard_group_per_gpu_gib:.2f} GiB",
            f"Projection batch: {self.projection_batch_gib:.2f} GiB",
            f"Full projection stack: {self.full_projection_stack_gib:.2f} GiB",
            f"Projection window: {self.projection_window_gib:.2f} GiB",
            f"Estimated TIGRE scratch: {self.estimated_tigre_scratch_gib:.2f} GiB",
            f"Projection residency: {self.projection_residency}",
            f"Vector cache policy: {self.vector_cache_policy}",
            f"Full current vector cached: {'yes' if self.full_current_vector_cached else 'no'}",
        ]
        if self.device_infos:
            lines.append("Selected GPU memory:")
            for info in self.device_infos:
                lines.append(
                    f"  GPU {info.gpu_id}: {info.name}, free/total {info.free_gib:.2f}/{info.total_gib:.2f} GiB, "
                    f"usable {info.usable_gib:.2f} GiB"
                )
        else:
            lines.append("Selected GPU memory: unavailable")
        if self.host_memory:
            lines.append(
                "System RAM available/total: "
                f"{float(self.host_memory.get('available_gib', 0.0)):.2f} / {float(self.host_memory.get('total_gib', 0.0)):.2f} GiB"
            )
        lines.extend(
            [
                f"Expected streamed H2D/D2H per normal: {self.transfer_estimate.streamed_h2d_gib_per_normal:.2f} / {self.transfer_estimate.streamed_d2h_gib_per_normal:.2f} GiB",
                f"Expected hybrid H2D/D2H per normal: {self.transfer_estimate.hybrid_h2d_gib_per_normal:.2f} / {self.transfer_estimate.hybrid_d2h_gib_per_normal:.2f} GiB",
                f"Expected projection H2D per normal: {self.transfer_estimate.projection_h2d_gib_per_normal:.2f} GiB",
            ]
        )
        if self.legacy_residency_note:
            lines.append(self.legacy_residency_note)
        lines.extend(f"Warning: {warning}" for warning in self.warnings)
        lines.extend(f"Recommendation: {item}" for item in self.recommendations)
        return lines

    def to_dict(self) -> dict[str, object]:
        shards_per_gpu = math.ceil(self.shard_count / float(max(1, self.gpu_count)))
        estimates = {
            "one_volume_gib": float(self.one_volume_gib),
            "one_shard_gib": float(self.one_shard_gib),
            "projection_batch_gib": float(self.projection_batch_gib),
            "full_projection_stack_gib": float(self.full_projection_stack_gib),
            "projection_window_gib": float(self.projection_window_gib),
            "host_solver_state_gib": float(self.host_solver_state_gib),
            "full_resident_solver_per_gpu_gib": float(self.full_resident_solver_per_gpu_gib),
            "hybrid_full_vector_per_gpu_gib": float(self.hybrid_full_vector_per_gpu_gib),
            "hybrid_shard_group_per_gpu_gib": float(self.hybrid_shard_group_per_gpu_gib),
            "estimated_tigre_scratch_gib": float(self.estimated_tigre_scratch_gib),
        }
        return {
            "requested_residency_mode": self.requested_mode,
            "effective_residency_mode": self.effective_mode,
            "execution_strategy": self.execution_strategy,
            "status": self.status,
            "reason": self.reason,
            "recommendations": list(self.recommendations),
            "warnings": list(self.warnings),
            "gpu_memory": [
                {
                    "gpu_id": info.gpu_id,
                    "name": info.name,
                    "total_gib": info.total_gib,
                    "free_gib": info.free_gib,
                    "usable_gib": info.usable_gib,
                    "safety_fraction": info.safety_fraction,
                    "reserve_gib": info.reserve_gib,
                    "min_free_gib": info.min_free_gib,
                }
                for info in self.device_infos
            ],
            "host_memory": dict(self.host_memory or {}),
            "volume_shape": list(self.volume_shape),
            "detector_shape": list(self.detector_shape),
            "projection_count": int(self.projection_count),
            "projection_batch_size": int(self.projection_batch_size),
            "projection_window_views": int(self.projection_window_views),
            "shard_count": int(self.shard_count),
            "shards_per_gpu": int(shards_per_gpu),
            "shard_group_slices": int(self.shard_group_slices),
            "shard_group_count": int(self.shard_group_count),
            "gpu_count": int(self.gpu_count),
            "estimates_gib": estimates,
            "transfer_estimates_gib_per_normal_matvec": self.transfer_estimate.to_dict(),
            "projection_residency": self.projection_residency,
            "vector_cache_policy": self.vector_cache_policy,
            "full_current_vector_cached": bool(self.full_current_vector_cached),
            "volume_state_factor": float(self.volume_state_factor),
            "legacy_residency_note": self.legacy_residency_note,
            # Compatibility fields kept for older diagnostics consumers.
            "residency_mode": self.effective_mode,
            "gmres_restart": int(self.gmres_restart),
            "host_volume_state_gb": float(self.host_volume_state_gb),
            "per_gpu_volume_state_gb": float(self.per_gpu_volume_state_gb),
            "projection_batch_gb": float(self.projection_batch_gib),
            "full_projection_stack_gb": float(self.full_projection_stack_gib),
            "estimated_tigre_scratch_gb": float(self.estimated_tigre_scratch_gib),
            "recommended_shard_count": int(self.recommended_shard_count),
        }

    def raise_if_unavailable_or_forbidden(self) -> None:
        if self.status == "error" or self.execution_strategy == "unavailable":
            raise V3ResidencyPlanError(self.reason)


def normalize_v3_residency_mode(value: str | None) -> str:
    normalized = str(value or "auto").strip().lower()
    if normalized in {"auto", "automatic"}:
        return "auto"
    if normalized in _STAGED_ALIASES:
        return "staged_tigre"
    if normalized in _STREAMED_ALIASES:
        return "device_tigre_streamed"
    if normalized in _HYBRID_ALIASES:
        return "device_tigre_hybrid"
    if normalized in _RESIDENT_ALIASES:
        return "device_tigre_resident"
    return normalized


def plan_v3_hybrid_residency(
    volume_shape: Sequence[int],
    detector_shape: Sequence[int],
    projection_count: int,
    *,
    projection_batch_size: int,
    shard_count: int | str,
    gpu_ids: Sequence[int] | None,
    residency_mode: str,
    gmres_restart: int,
    config: Any,
    system_memory_info: SystemMemoryInfo | Mapping[str, float] | None = None,
    gpu_memory_infos: Sequence[GPUMemoryInfo | V3DeviceMemoryInfo | Mapping[str, Any]] | None = None,
    native_bridge_available: bool,
) -> V3HybridExecutionPlan:
    volume_shape = _shape3(volume_shape)
    detector_shape = _shape2(detector_shape)
    projection_count = max(1, int(projection_count))
    projection_batch_size = max(1, min(projection_count, int(projection_batch_size)))
    gmres_restart = max(1, int(gmres_restart))
    selected_gpu_ids = tuple(int(value) for value in (gpu_ids or ()))
    gpu_count = max(1, len(selected_gpu_ids))
    resolved_shards = _resolve_shard_count(shard_count, volume_shape[0], gpu_count)
    rows, cols = detector_shape
    nz, ny, nx = volume_shape
    volume_bytes = _dtype_bytes(getattr(config, "primal_dtype", "float32"))
    tv_bytes = _dtype_bytes(getattr(config, "tv_dtype", "float32"))
    projection_bytes = _dtype_bytes(getattr(config, "projection_dtype", "float32"))
    one_volume_gib = nz * ny * nx * volume_bytes / _GIB
    one_shard_gib = one_volume_gib / float(max(1, resolved_shards))
    projection_batch_gib = projection_batch_size * rows * cols * projection_bytes / _GIB
    full_projection_stack_gib = projection_count * rows * cols * projection_bytes / _GIB
    per_view_projection_gib = rows * cols * projection_bytes / _GIB
    volume_state_factor = 6.0 + float(gmres_restart + 1) + 8.0 * (tv_bytes / max(1, volume_bytes))
    host_solver_state_gib = one_volume_gib * volume_state_factor
    shards_per_gpu = math.ceil(resolved_shards / float(gpu_count))
    full_resident_solver_per_gpu_gib = one_shard_gib * shards_per_gpu * volume_state_factor
    estimated_tigre_scratch_gib = 1.35 * one_shard_gib + 2.0 * projection_batch_gib
    recommended_shard_count = max(1, int(math.ceil(one_volume_gib / 3.0)))

    safety = _config_float(config, "vram_safety_fraction", 0.80)
    min_free = _config_float(config, "min_free_vram_gb", 2.0)
    reserve = _config_float(config, "reserve_vram_gb", 1.5)
    device_infos = _normalize_device_infos(gpu_memory_infos, selected_gpu_ids, safety, reserve, min_free)
    if not device_infos and selected_gpu_ids and native_bridge_available:
        device_infos = _query_cupy_device_infos(selected_gpu_ids, safety, reserve, min_free)
    if not device_infos and selected_gpu_ids:
        raw_infos = query_all_nvidia_gpu_memory()
        device_infos = _normalize_device_infos(raw_infos, selected_gpu_ids, safety, reserve, min_free)
    usable_min = min((info.usable_gib for info in device_infos), default=0.0)

    projection_pref = str(getattr(config, "projection_residency", "auto") or "auto").strip().lower()
    store_full_projection_stack = bool(getattr(config, "store_full_projection_stack_on_gpu", False))
    prefer_full_projection = bool(getattr(config, "prefer_full_projection_stack_on_gpu", True)) or store_full_projection_stack
    vector_pref = str(getattr(config, "vector_cache_policy", "auto") or "auto").strip().lower()
    prefer_full_vector = bool(getattr(config, "prefer_full_current_vector_cache", True))
    require_strict = bool(getattr(config, "require_strict_gpu_residency", False))
    require_full = bool(getattr(config, "require_full_solver_residency", False))

    explicit_window = _auto_or_int(getattr(config, "projection_window_views", "auto"))
    explicit_group_slices = _auto_or_int(getattr(config, "shard_group_slices", "auto"))
    shard_slices = max(1, int(math.ceil(nz / float(resolved_shards))))
    shard_group_slices = max(1, min(nz, explicit_group_slices or shard_slices))
    shard_group_count = max(1, int(math.ceil(nz / float(shard_group_slices))))
    active_group_gib = one_volume_gib * shard_group_slices / float(max(1, nz))

    full_projection_buffers_gib = 3.0 * full_projection_stack_gib
    full_projection_feasible = (
        projection_pref == "full_stack_gpu"
        or (projection_pref == "auto" and prefer_full_projection)
    ) and (not device_infos or full_projection_buffers_gib + estimated_tigre_scratch_gib + active_group_gib <= usable_min)
    if projection_pref == "host_pinned":
        projection_residency = "host_pinned"
        projection_window_views = explicit_window or projection_batch_size
    elif full_projection_feasible:
        projection_residency = "full_stack_gpu"
        projection_window_views = projection_count
    else:
        projection_residency = "windowed_gpu"
        projection_window_views = explicit_window or projection_batch_size
        if device_infos and per_view_projection_gib > 0.0:
            # Keep room for accumulator, contribution, residual/data views, and scratch.
            remaining = max(0.0, usable_min - estimated_tigre_scratch_gib - active_group_gib)
            max_views = max(1, int(math.floor(remaining / max(per_view_projection_gib * 3.0, 1.0e-12))))
            projection_window_views = min(projection_window_views, max_views)
    projection_window_views = max(1, min(projection_count, int(projection_window_views)))
    projection_window_gib = projection_window_views * rows * cols * projection_bytes / _GIB
    active_projection_gib = full_projection_stack_gib if projection_residency == "full_stack_gpu" else projection_window_gib

    owned_volume_gib = one_shard_gib * shards_per_gpu
    projection_buffers_gib = 3.0 * active_projection_gib
    hybrid_full_vector_per_gpu_gib = owned_volume_gib + projection_buffers_gib + 2.0 * one_shard_gib + estimated_tigre_scratch_gib
    hybrid_shard_group_per_gpu_gib = active_group_gib + projection_buffers_gib + 2.0 * active_group_gib + estimated_tigre_scratch_gib
    resident_required_gib = full_resident_solver_per_gpu_gib + estimated_tigre_scratch_gib + projection_batch_gib
    resident_fits = bool(device_infos) and resident_required_gib <= usable_min
    hybrid_full_fits = (not device_infos) or hybrid_full_vector_per_gpu_gib <= usable_min
    hybrid_group_fits = (not device_infos) or hybrid_shard_group_per_gpu_gib <= usable_min

    requested_mode = str(residency_mode or "auto").strip().lower()
    normalized = normalize_v3_residency_mode(requested_mode)
    legacy_note = ""
    if requested_mode in {"device", "device_tigre"}:
        legacy_note = (
            "residency_mode=device_tigre is interpreted as device_tigre_hybrid in V3. "
            "Use device_tigre_streamed for legacy one-shard streaming."
        )

    warnings: list[str] = []
    recommendations: list[str] = []
    status = "ok"
    reason = "Requested mode is available."
    effective_mode = normalized
    execution_strategy = "unavailable"

    if one_volume_gib >= 4.0:
        warnings.append("A 1024^3 float32 volume is about 4 GiB; GMRES basis storage dominates memory.")
    if host_solver_state_gib > 24.0:
        warnings.append("Estimated host V3 ADMM-GMRES state is large.")
        recommendations.append("Host ADMM-GMRES state is large. Reduce gmres_restart or use a host with more RAM.")
    if not device_infos and normalized not in {"staged_tigre"}:
        warnings.append("Selected GPU free/total VRAM could not be queried; native auto selection will be conservative.")
    if projection_residency == "full_stack_gpu":
        recommendations.append("Full projection stack fits in VRAM; projection data and residuals will remain on GPU.")
    elif projection_pref == "full_stack_gpu":
        warnings.append("Projection full-stack residency was requested but does not fit safely; using projection windows.")
        recommendations.append(f"Projection stack does not fit; using projection windows of {projection_window_views} views.")
    else:
        recommendations.append(f"Projection stack does not fit or was not preferred; using projection windows of {projection_window_views} views.")

    if normalized == "staged_tigre":
        if require_strict:
            status = "error"
            reason = "V3 strict GPU residency was requested, but staged_tigre uses stock TIGRE NumPy wrappers."
            execution_strategy = "unavailable"
        else:
            execution_strategy = "staged_tigre"
            reason = "Using staged_tigre stock TIGRE NumPy-wrapper fallback."
            warnings.append("staged_tigre preserves TIGRE physics but is not strict native device-pointer residency.")
    elif not native_bridge_available:
        if normalized == "auto" and not require_strict:
            effective_mode = "staged_tigre"
            execution_strategy = "staged_tigre"
            status = "fallback"
            reason = "Native bridge unavailable. Falling back to staged_tigre because strict residency is false."
            warnings.append(reason)
            recommendations.append("Build the native device_tigre bridge to enable hybrid GPU residency.")
        else:
            effective_mode = normalized if normalized != "auto" else "device_tigre_hybrid"
            execution_strategy = "unavailable"
            status = "error"
            reason = "V3 strict GPU residency was requested, but the native device_tigre bridge is unavailable."
    elif normalized == "device_tigre_streamed":
        effective_mode = "device_tigre_streamed"
        execution_strategy = "streamed_single_shard"
        reason = "Using legacy streamed native bridge behavior by request."
        recommendations.append("device_tigre_streamed is the lowest-VRAM native fallback; hybrid usually reduces transfers.")
    elif normalized == "device_tigre_resident":
        if resident_fits:
            effective_mode = "device_tigre_resident"
            execution_strategy = "resident_full_solver"
            reason = "Full ADMM-GMRES solver state fits safely in selected GPU VRAM."
        elif require_full:
            effective_mode = "device_tigre_resident"
            execution_strategy = "unavailable"
            status = "error"
            reason = (
                "device_tigre_resident was requested with require_full_solver_residency=true, "
                f"but estimated {resident_required_gib:.2f} GiB per GPU exceeds usable {usable_min:.2f} GiB."
            )
            recommendations.append("Do not force resident mode; use auto or device_tigre_hybrid.")
        else:
            status = "fallback"
            warnings.append(
                f"Requested device_tigre_resident, but full solver state does not fit: estimated {resident_required_gib:.2f} GiB per GPU, usable {usable_min:.2f} GiB."
            )
            effective_mode, execution_strategy, reason = _choose_hybrid_or_streamed(
                hybrid_full_fits,
                hybrid_group_fits,
                prefer_full_vector,
                vector_pref,
            )
    elif normalized in {"auto", "device_tigre_hybrid"}:
        if normalized == "auto" and resident_fits:
            effective_mode = "device_tigre_resident"
            execution_strategy = "resident_full_solver"
            reason = "Auto selected full resident solver state because the planner proved it fits safely."
        elif normalized == "auto":
            if resident_required_gib > 0.0:
                recommendations.append(
                    f"Full device_tigre_resident does not fit: estimated {resident_required_gib:.2f} GiB per GPU, usable {usable_min:.2f} GiB."
                )
            effective_mode, execution_strategy, reason = _choose_hybrid_or_streamed(
                hybrid_full_fits,
                hybrid_group_fits,
                prefer_full_vector,
                vector_pref,
            )
            if execution_strategy.startswith("hybrid"):
                status = "warning" if execution_strategy == "hybrid_shard_group" else "ok"
        else:
            effective_mode, execution_strategy, reason = _choose_hybrid_or_streamed(
                hybrid_full_fits,
                hybrid_group_fits,
                prefer_full_vector,
                vector_pref,
            )
            if effective_mode == "device_tigre_streamed":
                status = "fallback"
                warnings.append("Hybrid residency does not fit safely; falling back to legacy streamed native mode.")
    else:
        status = "error"
        reason = f"Unknown V3 residency mode: {residency_mode}"
        execution_strategy = "unavailable"

    if execution_strategy == "hybrid_full_current_vector":
        vector_cache_policy = "full_current_vector"
        full_current_vector_cached = True
        recommendations.append(
            "Using device_tigre_hybrid: solver vectors remain host canonical, but the current GMRES matvec vector will be cached on GPU during TIGRE operations."
        )
    elif execution_strategy == "hybrid_shard_group":
        vector_cache_policy = "shard_group"
        full_current_vector_cached = False
        recommendations.append("Only shard-group hybrid fits; increasing shard_count can reduce active shard memory.")
    elif execution_strategy == "resident_full_solver":
        vector_cache_policy = "full_solver_resident"
        full_current_vector_cached = True
    elif execution_strategy == "streamed_single_shard":
        vector_cache_policy = "off"
        full_current_vector_cached = False
    else:
        vector_cache_policy = "off" if vector_pref == "auto" else vector_pref
        full_current_vector_cached = False

    if vector_pref not in {"auto", vector_cache_policy} and vector_pref in {"off", "full_current_vector", "shard_group", "lru"}:
        vector_cache_policy = vector_pref
        full_current_vector_cached = vector_pref == "full_current_vector"

    streamed_h2d = resolved_shards * projection_count / float(projection_batch_size) * one_shard_gib
    streamed_d2h = resolved_shards * projection_count / float(projection_batch_size) * one_shard_gib
    hybrid_h2d = one_volume_gib if full_current_vector_cached else shard_group_count * active_group_gib
    hybrid_d2h = one_volume_gib
    projection_h2d = 0.0 if projection_residency in {"full_stack_gpu", "windowed_gpu"} else full_projection_stack_gib
    transfer = V3TransferEstimate(
        streamed_h2d_gib_per_normal=float(streamed_h2d),
        streamed_d2h_gib_per_normal=float(streamed_d2h),
        hybrid_h2d_gib_per_normal=float(hybrid_h2d),
        hybrid_d2h_gib_per_normal=float(hybrid_d2h),
        projection_h2d_gib_per_normal=float(projection_h2d),
        notes=(
            "Transfer estimates are approximate and count volume/projection payloads, not CUDA allocator overhead.",
            "Hybrid estimates assume input shard caches are valid only within one operator call.",
        ),
    )

    host_memory = _host_memory_dict(system_memory_info if system_memory_info is not None else query_system_memory())
    return V3HybridExecutionPlan(
        requested_mode=requested_mode or "auto",
        effective_mode=effective_mode,
        execution_strategy=execution_strategy,
        status=status,
        reason=reason,
        volume_shape=volume_shape,
        detector_shape=detector_shape,
        projection_count=projection_count,
        projection_batch_size=projection_batch_size,
        projection_window_views=projection_window_views,
        shard_count=resolved_shards,
        shard_group_slices=shard_group_slices,
        shard_group_count=shard_group_count,
        gpu_count=gpu_count,
        device_infos=device_infos,
        one_volume_gib=float(one_volume_gib),
        one_shard_gib=float(one_shard_gib),
        full_projection_stack_gib=float(full_projection_stack_gib),
        projection_window_gib=float(projection_window_gib),
        host_solver_state_gib=float(host_solver_state_gib),
        full_resident_solver_per_gpu_gib=float(full_resident_solver_per_gpu_gib),
        hybrid_full_vector_per_gpu_gib=float(hybrid_full_vector_per_gpu_gib),
        hybrid_shard_group_per_gpu_gib=float(hybrid_shard_group_per_gpu_gib),
        estimated_tigre_scratch_gib=float(estimated_tigre_scratch_gib),
        projection_residency=projection_residency,
        vector_cache_policy=vector_cache_policy,
        full_current_vector_cached=bool(full_current_vector_cached),
        recommendations=tuple(dict.fromkeys(recommendations)),
        warnings=tuple(dict.fromkeys(warnings)),
        transfer_estimate=transfer,
        volume_state_factor=float(volume_state_factor),
        projection_batch_gib=float(projection_batch_gib),
        host_memory=host_memory,
        recommended_shard_count=int(recommended_shard_count),
        legacy_residency_note=legacy_note,
    )


class DeviceBufferPool:
    def __init__(self, cp, device_budgets: Mapping[int, float] | None = None, logger: Callable[[str], None] | None = None):
        self.cp = cp
        self.device_budgets = {int(k): float(v) for k, v in (device_budgets or {}).items()}
        self.logger = logger
        self._free: dict[tuple[int | None, tuple[int, ...], str], list[Any]] = {}
        self.approx_allocated_bytes: dict[int | None, int] = {}
        self.buffer_reuses = 0
        self.buffer_allocations = 0
        self.pool_trims = 0

    def empty(self, shape, dtype, gpu_id: int | None, *, tag: str = ""):
        key = self._key(shape, dtype, gpu_id)
        bucket = self._free.get(key)
        if bucket:
            self.buffer_reuses += 1
            return bucket.pop()
        with xp_device(self.cp, gpu_id):
            array = self.cp.empty(shape, dtype=dtype)
        self.buffer_allocations += 1
        self.approx_allocated_bytes[gpu_id] = self.approx_allocated_bytes.get(gpu_id, 0) + int(array.nbytes)
        return array

    def zeros(self, shape, dtype, gpu_id: int | None, *, tag: str = ""):
        array = self.empty(shape, dtype, gpu_id, tag=tag)
        # CuPy mutation must run while the array's owning device is current.
        with xp_device(self.cp, gpu_id):
            array.fill(0)
        return array

    def release(self, array, *, tag: str = "") -> None:
        if array is None:
            return
        key = self._key(tuple(int(v) for v in array.shape), array.dtype, _device_id(array))
        self._free.setdefault(key, []).append(array)
        self.trim_if_needed(_device_id(array), force=False)

    def trim_if_needed(self, gpu_id: int | None = None, *, force: bool = False) -> None:
        if not force:
            if gpu_id is None:
                return
            budget_gib = self.device_budgets.get(int(gpu_id), 0.0)
            current_gib = self.approx_allocated_bytes.get(gpu_id, 0) / _GIB
            if budget_gib <= 0.0 or current_gib <= budget_gib:
                return
        target_gpu_ids = self._target_gpu_ids(gpu_id)
        if gpu_id is None and not target_gpu_ids:
            return
        for key in list(self._free):
            if gpu_id is None or key[0] in target_gpu_ids:
                self._free[key].clear()
                self._free.pop(key, None)
        for target_gpu_id in target_gpu_ids or ([None] if gpu_id is None else []):
            try:
                with xp_device(self.cp, target_gpu_id):
                    self.cp.get_default_memory_pool().free_all_blocks()
                    self.cp.get_default_pinned_memory_pool().free_all_blocks()
            except Exception:
                pass
        self.pool_trims += 1

    def report_lines(self) -> list[str]:
        return [
            "V3 device buffer pool",
            f"Buffer allocations: {self.buffer_allocations}",
            f"Buffer reuses: {self.buffer_reuses}",
            f"Pool trims: {self.pool_trims}",
        ]

    def _key(self, shape, dtype, gpu_id: int | None) -> tuple[int | None, tuple[int, ...], str]:
        return (None if gpu_id is None else int(gpu_id), tuple(int(v) for v in shape), str(np.dtype(dtype)))

    def _target_gpu_ids(self, gpu_id: int | None) -> list[int]:
        if gpu_id is not None:
            return [int(gpu_id)]
        ids = {int(value) for value in self.device_budgets}
        ids.update(int(key[0]) for key in self._free if key[0] is not None)
        ids.update(int(value) for value in self.approx_allocated_bytes if value is not None)
        return sorted(ids)


@dataclass
class HybridShardCacheEntry:
    host_array: np.ndarray
    device_array: Any | None
    gpu_id: int | None
    host_valid: bool
    device_valid: bool
    dirty_on_device: bool
    nbytes: int
    last_used: int


class HybridResidencyManager:
    def __init__(self, cp, plan: V3HybridExecutionPlan, buffer_pool: DeviceBufferPool, logger: Callable[[str], None] | None = None):
        self.cp = cp
        self.plan = plan
        self.buffer_pool = buffer_pool
        self.logger = logger
        self._entries: dict[int, HybridShardCacheEntry] = {}
        self._tick = 0
        self.cache_hits = 0
        self.cache_misses = 0
        self.h2d_volume_gib = 0.0
        self.d2h_volume_gib = 0.0

    def ensure_shard_device(self, host_array: np.ndarray, shard, *, mode: str = "read", owner_gpu_id: int | None = None):
        key = id(host_array)
        self._tick += 1
        entry = self._entries.get(key)
        if entry is not None and entry.device_valid and entry.gpu_id == owner_gpu_id and entry.device_array is not None:
            entry.last_used = self._tick
            self.cache_hits += 1
            return entry.device_array
        self.cache_misses += 1
        host_contig = np.ascontiguousarray(host_array, dtype=np.float32)
        dev = self.buffer_pool.empty(host_contig.shape, self.cp.float32, owner_gpu_id, tag="volume_shard_cache")
        with xp_device(self.cp, owner_gpu_id):
            try:
                dev.set(host_contig)
            except Exception:
                dev[...] = self.cp.asarray(host_contig, dtype=self.cp.float32)
        self.h2d_volume_gib += host_contig.nbytes / _GIB
        self._entries[key] = HybridShardCacheEntry(
            host_array=host_array,
            device_array=dev,
            gpu_id=owner_gpu_id,
            host_valid=True,
            device_valid=True,
            dirty_on_device=mode != "read",
            nbytes=int(host_contig.nbytes),
            last_used=self._tick,
        )
        return dev

    def copy_shard_to_host(self, device_array, host_array: np.ndarray, *, accumulate: bool = False) -> None:
        value = _asnumpy(self.cp, device_array)
        if accumulate:
            host_array[...] += value
        else:
            host_array[...] = value
        self.d2h_volume_gib += host_array.nbytes / _GIB

    def evict_until_under_budget(self, gpu_id: int | None = None) -> None:
        # The conservative production policy is call-scoped caching. Budget pressure
        # therefore evicts all matching call-local entries instead of risking stale data.
        for key, entry in list(self._entries.items()):
            if gpu_id is None or entry.gpu_id == gpu_id:
                if entry.device_array is not None:
                    self.buffer_pool.release(entry.device_array, tag="evict_shard_cache")
                self._entries.pop(key, None)

    def invalidate(self, host_array: np.ndarray) -> None:
        entry = self._entries.pop(id(host_array), None)
        if entry is not None and entry.device_array is not None:
            self.buffer_pool.release(entry.device_array, tag="invalidate_shard_cache")

    def clear(self) -> None:
        for entry in list(self._entries.values()):
            if entry.device_array is not None:
                self.buffer_pool.release(entry.device_array, tag="clear_shard_cache")
        self._entries.clear()


def apply_projection_weights_gpu(
    y_dev,
    weights,
    *,
    squared: bool,
    indices_or_window,
    cp,
):
    if weights is None:
        return y_dev
    indices = None if indices_or_window is None else np.asarray(indices_or_window, dtype=np.int64)
    device_context = getattr(y_dev, "device", None)
    if device_context is None or not hasattr(device_context, "__enter__"):
        device_context = nullcontext()
    with device_context:
        w_dev = cp.asarray(weights, dtype=cp.float32)
        if w_dev.ndim == 1:
            if indices is not None:
                w_dev = w_dev[cp.asarray(indices, dtype=getattr(cp, "int64", np.int64))]
            if int(w_dev.shape[0]) != int(y_dev.shape[0]):
                raise ValueError(f"Projection weight length {w_dev.shape[0]} does not match projection views {y_dev.shape[0]}.")
            factors = w_dev[:, None, None]
        elif w_dev.ndim == 3:
            if indices is not None:
                w_dev = w_dev[cp.asarray(indices, dtype=getattr(cp, "int64", np.int64))]
            if tuple(int(v) for v in w_dev.shape) != tuple(int(v) for v in y_dev.shape):
                raise ValueError(f"Projection weight shape {tuple(w_dev.shape)} does not match projections {tuple(y_dev.shape)}.")
            factors = w_dev
        else:
            raise ValueError(f"Projection weights must be 1-D or 3-D, got shape {tuple(w_dev.shape)}.")
        if squared:
            factors = factors * factors
        y_dev *= factors
    return y_dev


def _choose_hybrid_or_streamed(
    hybrid_full_fits: bool,
    hybrid_group_fits: bool,
    prefer_full_vector: bool,
    vector_pref: str,
) -> tuple[str, str, str]:
    if vector_pref == "off":
        return "device_tigre_streamed", "streamed_single_shard", "Vector cache policy is off; using legacy streamed native mode."
    if hybrid_full_fits and (prefer_full_vector or vector_pref == "full_current_vector"):
        return (
            "device_tigre_hybrid",
            "hybrid_full_current_vector",
            "Using hybrid full-current-vector residency for each normal/data-gradient operator call.",
        )
    if hybrid_group_fits:
        return (
            "device_tigre_hybrid",
            "hybrid_shard_group",
            "Using hybrid shard-group residency because full-current-vector caching does not fit safely.",
        )
    if hybrid_full_fits:
        return (
            "device_tigre_hybrid",
            "hybrid_full_current_vector",
            "Using hybrid full-current-vector residency for each normal/data-gradient operator call.",
        )
    return "device_tigre_streamed", "streamed_single_shard", "Hybrid working sets do not fit safely; using streamed single-shard native fallback."


def _normalize_device_infos(
    infos: Sequence[GPUMemoryInfo | V3DeviceMemoryInfo | Mapping[str, Any]] | None,
    selected_gpu_ids: tuple[int, ...],
    safety: float,
    reserve: float,
    min_free: float,
) -> tuple[V3DeviceMemoryInfo, ...]:
    if not infos:
        return ()
    selected = set(selected_gpu_ids)
    values: list[V3DeviceMemoryInfo] = []
    for item in infos:
        if isinstance(item, V3DeviceMemoryInfo):
            gpu_id = int(item.gpu_id)
            total = float(item.total_gib)
            free = float(item.free_gib)
            name = item.name
        elif isinstance(item, GPUMemoryInfo):
            gpu_id = int(item.gpu_id)
            total = float(item.total_gb)
            free = float(item.free_gb)
            name = item.name
        else:
            gpu_id = int(item.get("gpu_id", item.get("id", 0)))
            total = float(item.get("total_gib", item.get("total_gb", 0.0)))
            free = float(item.get("free_gib", item.get("free_gb", 0.0)))
            name = str(item.get("name", f"GPU {gpu_id}"))
        if selected and gpu_id not in selected:
            continue
        usable = max(0.0, free * safety - reserve - min_free)
        values.append(V3DeviceMemoryInfo(gpu_id, name, total, free, usable, safety, reserve, min_free))
    if selected:
        values.sort(key=lambda info: selected_gpu_ids.index(info.gpu_id) if info.gpu_id in selected_gpu_ids else 9999)
    return tuple(values)


def _query_cupy_device_infos(
    selected_gpu_ids: tuple[int, ...],
    safety: float,
    reserve: float,
    min_free: float,
) -> tuple[V3DeviceMemoryInfo, ...]:
    try:
        import cupy as cp
    except Exception:
        return ()
    infos: list[V3DeviceMemoryInfo] = []
    for gpu_id in selected_gpu_ids:
        try:
            with cp.cuda.Device(int(gpu_id)):
                free_bytes, total_bytes = cp.cuda.runtime.memGetInfo()
                props = cp.cuda.runtime.getDeviceProperties(int(gpu_id))
                raw_name = props.get("name", b"GPU") if isinstance(props, dict) else b"GPU"
                name = raw_name.decode("utf-8", "replace") if isinstance(raw_name, bytes) else str(raw_name)
        except Exception:
            continue
        free = float(free_bytes) / _GIB
        total = float(total_bytes) / _GIB
        usable = max(0.0, free * safety - reserve - min_free)
        infos.append(V3DeviceMemoryInfo(int(gpu_id), name, total, free, usable, safety, reserve, min_free))
    return tuple(infos)


def _host_memory_dict(info: SystemMemoryInfo | Mapping[str, float] | None) -> dict[str, float]:
    if info is None:
        return {}
    if isinstance(info, SystemMemoryInfo):
        return {"total_gib": float(info.total_gb), "available_gib": float(info.available_gb)}
    total = float(info.get("total_gib", info.get("total_gb", 0.0)))
    available = float(info.get("available_gib", info.get("available_gb", 0.0)))
    return {"total_gib": total, "available_gib": available}


def _shape3(values: Sequence[int]) -> tuple[int, int, int]:
    shape = tuple(int(v) for v in values)
    if len(shape) != 3 or min(shape) <= 0:
        raise ValueError(f"Volume shape must be positive z/y/x, got {shape}.")
    return shape


def _shape2(values: Sequence[int]) -> tuple[int, int]:
    shape = tuple(int(v) for v in values)
    if len(shape) != 2 or min(shape) <= 0:
        raise ValueError(f"Detector shape must be positive rows/cols, got {shape}.")
    return shape


def _dtype_bytes(value: str) -> int:
    return int(_DTYPE_BYTES.get(str(value or "float32").strip().lower(), 4))


def _resolve_shard_count(shard_count: int | str, nz: int, gpu_count: int) -> int:
    if isinstance(shard_count, str) and str(shard_count).strip().lower() == "auto":
        base = max(1, int(math.ceil(nz / 128.0)))
        return max(1, min(nz, base * max(1, int(gpu_count))))
    return max(1, min(nz, int(shard_count)))


def _auto_or_int(value: Any) -> int | None:
    if isinstance(value, str) and value.strip().lower() == "auto":
        return None
    if value is None:
        return None
    return max(1, int(value))


def _config_float(config: Any, name: str, default: float) -> float:
    try:
        return float(getattr(config, name))
    except Exception:
        return float(default)


def _device_id(array) -> int | None:
    device = getattr(array, "device", None)
    if device is None:
        return None
    return getattr(device, "id", None)


def _asnumpy(cp, array) -> np.ndarray:
    asnumpy = getattr(cp, "asnumpy", None)
    if callable(asnumpy):
        return np.ascontiguousarray(asnumpy(array), dtype=np.float32)
    get = getattr(array, "get", None)
    if callable(get):
        array = get()
    return np.ascontiguousarray(np.asarray(array), dtype=np.float32)
