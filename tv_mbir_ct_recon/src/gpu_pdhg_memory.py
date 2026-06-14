from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

from .config import GPUResidentPDHGConfig


_GB = 1024.0**3
_DTYPE_BYTES = {
    "float16": 2,
    "half": 2,
    "fp16": 2,
    "float32": 4,
    "single": 4,
    "fp32": 4,
}


@dataclass(frozen=True)
class GPUResidentPDHGMemoryPlan:
    volume_shape: tuple[int, int, int]
    projection_shape: tuple[int, int, int]
    gpu_count: int
    batch_views: int
    tv_dual_dtype: str
    projection_dtype: str
    per_gpu_required_gb: float
    per_gpu_persistent_gb: float
    per_gpu_batch_gb: float
    projected_available_gb: float | None
    checkpoint_every: int
    preview_every: int
    warnings: tuple[str, ...] = ()

    def report_lines(self) -> list[str]:
        lines = [
            "GPU-resident PDHG memory plan",
            "-----------------------------",
            f"Volume shape z/y/x: {self.volume_shape[0]} x {self.volume_shape[1]} x {self.volume_shape[2]}",
            f"Projection stack views/rows/cols: {self.projection_shape[0]} x {self.projection_shape[1]} x {self.projection_shape[2]}",
            f"Selected GPU count: {self.gpu_count}",
            f"Projection batch views: {self.batch_views}",
            f"TV dual dtype: {self.tv_dual_dtype}",
            f"Projection/data dual dtype: {self.projection_dtype}",
            f"Estimated persistent arrays per GPU: {self.per_gpu_persistent_gb:.2f} GB",
            f"Estimated projection batch/transient arrays per GPU: {self.per_gpu_batch_gb:.2f} GB",
            f"Estimated total resident requirement per GPU: {self.per_gpu_required_gb:.2f} GB",
            f"Recommended checkpoint interval: {self.checkpoint_every}",
            f"Recommended preview interval: {self.preview_every}",
        ]
        if self.projected_available_gb is not None:
            lines.append(f"Planner VRAM budget per GPU after safety fraction: {self.projected_available_gb:.2f} GB")
        lines.extend(self.warnings)
        return lines


def plan_gpu_pdhg_memory(
    volume_shape: Sequence[int],
    projection_shape: Sequence[int],
    config: GPUResidentPDHGConfig,
    *,
    gpu_count: int = 1,
    min_free_vram_gb: float | None = None,
) -> GPUResidentPDHGMemoryPlan:
    volume_shape = tuple(int(value) for value in volume_shape)
    projection_shape = tuple(int(value) for value in projection_shape)
    if len(volume_shape) != 3:
        raise ValueError(f"volume_shape must be 3-D, got {volume_shape}")
    if len(projection_shape) != 3:
        raise ValueError(f"projection_shape must be 3-D, got {projection_shape}")
    gpu_count = max(1, int(gpu_count))
    view_count, rows, cols = projection_shape
    volume_elems = _product(volume_shape)
    projection_elems = max(0, int(view_count)) * max(0, int(rows)) * max(0, int(cols))
    shard_views = int(math.ceil(max(0, view_count) / float(gpu_count)))

    primal_bytes = _dtype_bytes(config.primal_dtype)
    projection_bytes = _dtype_bytes(config.projection_dtype)
    data_dual_bytes = _dtype_bytes(config.data_dual_dtype)
    tv_dual_dtype = _normalize_dtype(config.tv_dual_dtype)
    tv_dual_bytes = _dtype_bytes(tv_dual_dtype)

    batch_views = _resolve_batch_views(
        config.batch_views,
        view_count,
        rows,
        cols,
        volume_elems,
        gpu_count,
        primal_bytes,
        projection_bytes,
        data_dual_bytes,
        tv_dual_bytes,
        float(config.memory_safety_fraction),
        min_free_vram_gb,
    )

    # x, x_bar, x_old, accumulated gradient, power-iteration scratch.
    persistent_volume_bytes = 5.0 * volume_elems * primal_bytes
    # px, py, pz resident TV duals.
    persistent_tv_bytes = 3.0 * volume_elems * tv_dual_bytes
    # Local projection shard: b_i and q_i.
    persistent_projection_bytes = shard_views * rows * cols * (projection_bytes + data_dual_bytes)
    # Forward output, residual/update work, projector implementation scratch estimate.
    batch_projection_bytes = batch_views * rows * cols * projection_bytes * 3.0
    projector_scratch_bytes = 1.50 * volume_elems * primal_bytes
    allocator_overhead_bytes = 0.15 * (
        persistent_volume_bytes
        + persistent_tv_bytes
        + persistent_projection_bytes
        + batch_projection_bytes
        + projector_scratch_bytes
    )
    persistent_gb = (persistent_volume_bytes + persistent_tv_bytes + persistent_projection_bytes) / _GB
    batch_gb = (batch_projection_bytes + projector_scratch_bytes + allocator_overhead_bytes) / _GB
    required_gb = persistent_gb + batch_gb
    budget = None if min_free_vram_gb is None else max(0.0, float(min_free_vram_gb) * float(config.memory_safety_fraction))
    warnings: list[str] = []
    if budget is not None and required_gb > budget:
        warnings.append(
            "Warning: estimated resident PDHG requirement exceeds the configured safety budget; "
            "reduce batch_views, volume size, or use GPUs with more free VRAM."
        )
    if view_count > 0 and batch_views >= view_count and view_count > 64:
        warnings.append("Projection batching resolved to full-stack batches; this may need large projector scratch memory.")

    checkpoint_every = max(1, int(config.checkpoint_every))
    preview_every = max(1, int(config.preview_every))
    return GPUResidentPDHGMemoryPlan(
        volume_shape=volume_shape,
        projection_shape=projection_shape,
        gpu_count=gpu_count,
        batch_views=max(1, int(batch_views)),
        tv_dual_dtype=tv_dual_dtype,
        projection_dtype=_normalize_dtype(config.projection_dtype),
        per_gpu_required_gb=float(required_gb),
        per_gpu_persistent_gb=float(persistent_gb),
        per_gpu_batch_gb=float(batch_gb),
        projected_available_gb=budget,
        checkpoint_every=checkpoint_every,
        preview_every=preview_every,
        warnings=tuple(warnings),
    )


def _resolve_batch_views(
    requested: int | str,
    view_count: int,
    rows: int,
    cols: int,
    volume_elems: int,
    gpu_count: int,
    primal_bytes: int,
    projection_bytes: int,
    data_dual_bytes: int,
    tv_dual_bytes: int,
    safety_fraction: float,
    min_free_vram_gb: float | None,
) -> int:
    view_count = max(1, int(view_count))
    if not isinstance(requested, str):
        return max(1, min(view_count, int(requested)))
    if str(requested).strip().lower() != "auto":
        return max(1, min(view_count, int(requested)))
    if min_free_vram_gb is None or min_free_vram_gb <= 0:
        return min(view_count, 32)

    budget_bytes = float(min_free_vram_gb) * _GB * max(0.05, min(0.95, float(safety_fraction)))
    persistent_bytes = (
        5.0 * volume_elems * primal_bytes
        + 3.0 * volume_elems * tv_dual_bytes
        + math.ceil(view_count / float(max(1, gpu_count))) * rows * cols * (projection_bytes + data_dual_bytes)
        + 1.50 * volume_elems * primal_bytes
    )
    per_view_bytes = max(1, rows * cols * projection_bytes * 3)
    available_for_views = max(0.0, budget_bytes - 1.15 * persistent_bytes)
    candidate = int(available_for_views // per_view_bytes)
    if min_free_vram_gb <= 26.0:
        candidate = min(candidate, 32)
    elif min_free_vram_gb <= 90.0:
        candidate = min(candidate, 128)
    return max(1, min(view_count, candidate if candidate > 0 else 16))


def _product(values: Sequence[int]) -> int:
    total = 1
    for value in values:
        total *= max(0, int(value))
    return int(total)


def _normalize_dtype(value: str) -> str:
    normalized = str(value or "float32").strip().lower()
    if normalized in {"float16", "half", "fp16"}:
        return "float16"
    return "float32"


def _dtype_bytes(value: str) -> int:
    return int(_DTYPE_BYTES.get(str(value or "float32").strip().lower(), 4))
