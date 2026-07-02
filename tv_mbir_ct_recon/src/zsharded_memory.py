from __future__ import annotations

from typing import Any, Mapping, Sequence

from .memory_utils import GPUMemoryInfo, SystemMemoryInfo
from .v3_residency import (
    V3DeviceMemoryInfo,
    V3HybridExecutionPlan,
    normalize_v3_residency_mode,
    plan_v3_hybrid_residency,
)


ZShardedMemoryPlan = V3HybridExecutionPlan


class _LegacyPlannerConfig:
    vram_safety_fraction = 0.80
    min_free_vram_gb = 2.0
    reserve_vram_gb = 1.5
    projection_residency = "auto"
    vector_cache_policy = "auto"
    shard_group_slices = "auto"
    projection_window_views = "auto"
    prefer_full_projection_stack_on_gpu = True
    prefer_full_current_vector_cache = True
    require_strict_gpu_residency = False
    require_full_solver_residency = False
    store_full_projection_stack_on_gpu = False
    primal_dtype = "float32"
    tv_dtype = "float32"
    projection_dtype = "float32"


def plan_zsharded_admm_memory(
    volume_shape: Sequence[int],
    detector_shape: Sequence[int],
    projection_count: int,
    *,
    projection_batch_size: int = 32,
    shard_count: int | str = "auto",
    gpu_count: int = 1,
    gpu_ids: Sequence[int] | None = None,
    residency_mode: str = "staged_tigre",
    gmres_restart: int = 12,
    primal_dtype: str = "float32",
    tv_dtype: str = "float32",
    projection_dtype: str = "float32",
    volume_state_factor: float | None = None,
    config: Any | None = None,
    system_memory_info: SystemMemoryInfo | Mapping[str, float] | None = None,
    gpu_memory_infos: Sequence[GPUMemoryInfo | V3DeviceMemoryInfo | Mapping[str, Any]] | None = None,
    native_bridge_available: bool = True,
) -> ZShardedMemoryPlan:
    cfg = config or _LegacyPlannerConfig()
    for name, value in {
        "primal_dtype": primal_dtype,
        "tv_dtype": tv_dtype,
        "projection_dtype": projection_dtype,
    }.items():
        if not hasattr(cfg, name):
            setattr(cfg, name, value)
    if volume_state_factor is not None:
        # Kept for API compatibility. The production planner owns the formula;
        # callers should pass gmres_restart instead of overriding it.
        pass
    if gpu_ids is None:
        gpu_ids = tuple(range(max(1, int(gpu_count))))
    return plan_v3_hybrid_residency(
        volume_shape,
        detector_shape,
        projection_count,
        projection_batch_size=projection_batch_size,
        shard_count=shard_count,
        gpu_ids=gpu_ids,
        residency_mode=residency_mode,
        gmres_restart=gmres_restart,
        config=cfg,
        system_memory_info=system_memory_info,
        gpu_memory_infos=gpu_memory_infos,
        native_bridge_available=bool(native_bridge_available),
    )


def _normalize_residency_mode_name(value: str) -> str:
    return normalize_v3_residency_mode(value)


def _is_resident_device_mode(value: str) -> bool:
    return normalize_v3_residency_mode(value) == "device_tigre_resident"
