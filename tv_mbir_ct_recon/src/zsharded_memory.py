from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence


_GB = 1024.0**3
_DTYPE_BYTES = {
    "float16": 2,
    "fp16": 2,
    "half": 2,
    "float32": 4,
    "fp32": 4,
    "single": 4,
    "float64": 8,
}


@dataclass(frozen=True)
class ZShardedMemoryPlan:
    volume_shape: tuple[int, int, int]
    detector_shape: tuple[int, int]
    projection_count: int
    projection_batch_size: int
    shard_count: int
    gpu_count: int
    residency_mode: str
    gmres_restart: int
    host_volume_state_gb: float
    per_gpu_volume_state_gb: float
    projection_batch_gb: float
    full_projection_stack_gb: float
    staged_host_buffer_gb: float
    estimated_tigre_scratch_gb: float
    recommended_shard_count: int
    warnings: tuple[str, ...] = ()

    def report_lines(self) -> list[str]:
        shards_per_gpu = math.ceil(self.shard_count / float(max(1, self.gpu_count)))
        gpu_state_label = (
            "Estimated per-GPU resident solver state"
            if _is_resident_device_mode(self.residency_mode)
            else "Estimated per-GPU active shard state"
        )
        lines = [
            "TomoAnchor V3 z-sharded ADMM-GMRES memory plan",
            "------------------------------------------------",
            f"Volume shape z/y/x: {self.volume_shape[0]} x {self.volume_shape[1]} x {self.volume_shape[2]}",
            f"Detector rows/cols: {self.detector_shape[0]} x {self.detector_shape[1]}",
            f"Projection views: {self.projection_count}",
            f"Projection batch size: {self.projection_batch_size}",
            f"Shard count: {self.shard_count}",
            f"GPU count: {self.gpu_count}",
            f"Shards per GPU: {shards_per_gpu}",
            f"Residency mode: {self.residency_mode}",
            f"GMRES restart: {self.gmres_restart}",
            f"Estimated host solver volume-like state: {self.host_volume_state_gb:.2f} GiB",
            f"{gpu_state_label}: {self.per_gpu_volume_state_gb:.2f} GiB",
            f"Projection batch: {self.projection_batch_gb:.2f} GiB",
            f"Full projection stack: {self.full_projection_stack_gb:.2f} GiB",
            f"Staged host buffers: {self.staged_host_buffer_gb:.2f} GiB",
            f"Estimated TIGRE scratch: {self.estimated_tigre_scratch_gb:.2f} GiB",
            f"Scratch-oriented recommended shard count: {self.recommended_shard_count}",
        ]
        lines.extend(self.warnings)
        return lines

    def to_dict(self) -> dict[str, object]:
        shards_per_gpu = math.ceil(self.shard_count / float(max(1, self.gpu_count)))
        return {
            "volume_shape": list(self.volume_shape),
            "detector_shape": list(self.detector_shape),
            "projection_count": int(self.projection_count),
            "projection_batch_size": int(self.projection_batch_size),
            "shard_count": int(self.shard_count),
            "gpu_count": int(self.gpu_count),
            "shards_per_gpu": int(shards_per_gpu),
            "residency_mode": str(self.residency_mode),
            "gmres_restart": int(self.gmres_restart),
            "host_volume_state_gb": float(self.host_volume_state_gb),
            "per_gpu_volume_state_gb": float(self.per_gpu_volume_state_gb),
            "projection_batch_gb": float(self.projection_batch_gb),
            "full_projection_stack_gb": float(self.full_projection_stack_gb),
            "staged_host_buffer_gb": float(self.staged_host_buffer_gb),
            "estimated_tigre_scratch_gb": float(self.estimated_tigre_scratch_gb),
            "recommended_shard_count": int(self.recommended_shard_count),
            "warnings": list(self.warnings),
        }


def plan_zsharded_admm_memory(
    volume_shape: Sequence[int],
    detector_shape: Sequence[int],
    projection_count: int,
    *,
    projection_batch_size: int = 32,
    shard_count: int | str = "auto",
    gpu_count: int = 1,
    residency_mode: str = "staged_tigre",
    gmres_restart: int = 12,
    primal_dtype: str = "float32",
    tv_dtype: str = "float32",
    projection_dtype: str = "float32",
    volume_state_factor: float | None = None,
) -> ZShardedMemoryPlan:
    volume_shape = tuple(int(value) for value in volume_shape)
    detector_shape = tuple(int(value) for value in detector_shape)
    projection_count = max(1, int(projection_count))
    projection_batch_size = max(1, min(projection_count, int(projection_batch_size)))
    gpu_count = max(1, int(gpu_count))
    gmres_restart = max(1, int(gmres_restart))
    rows, cols = detector_shape
    nz, ny, nx = volume_shape
    primal_bytes = _dtype_bytes(primal_dtype)
    tv_bytes = _dtype_bytes(tv_dtype)
    projection_bytes = _dtype_bytes(projection_dtype)
    normalized_residency_mode = _normalize_residency_mode_name(residency_mode)
    resident_device_mode = _is_resident_device_mode(normalized_residency_mode)
    one_volume_gb = nz * ny * nx * primal_bytes / _GB
    if volume_state_factor is None:
        # x, x_prev, rhs, matvec result, residual, GMRES basis, d/u gradients, and TV scratch.
        volume_state_factor = 6.0 + float(gmres_restart + 1) + 8.0 * (tv_bytes / max(1, primal_bytes))
    resolved_shards = _resolve_shard_count(shard_count, nz, gpu_count)
    shard_volume_gb = one_volume_gb / max(1, resolved_shards)
    shards_per_gpu = math.ceil(resolved_shards / float(gpu_count))
    host_volume_state_gb = 0.0 if resident_device_mode else one_volume_gb * float(volume_state_factor)
    if resident_device_mode:
        per_gpu_volume_state_gb = shard_volume_gb * shards_per_gpu * float(volume_state_factor)
    else:
        per_gpu_volume_state_gb = shard_volume_gb
    projection_batch_gb = projection_batch_size * rows * cols * projection_bytes / _GB
    full_projection_stack_gb = projection_count * rows * cols * projection_bytes / _GB
    staged_host_buffer_gb = 2.0 * projection_batch_gb if normalized_residency_mode == "staged_tigre" else 0.0
    estimated_tigre_scratch_gb = 1.35 * shard_volume_gb + 2.0 * projection_batch_gb
    recommended = max(1, int(math.ceil(one_volume_gb / 3.0)))
    warnings: list[str] = []
    if one_volume_gb >= 4.0:
        warnings.append("Note: a 1024^3 float32 volume is about 4 GiB; GMRES basis storage dominates memory.")
    if resident_device_mode and gpu_count == 1 and resolved_shards > 1:
        warnings.append(
            "Note: in device_tigre_resident with one selected GPU, all V3 z-shards are resident on that GPU; "
            "sharding reduces per-call TIGRE scratch, not total ADMM/GMRES solver-state memory."
        )
    if not resident_device_mode:
        warnings.append(
            "Note: V3 streams one active z-shard through GPU for TIGRE Ax/Atb; ADMM-GMRES vectors remain host-resident."
        )
    if host_volume_state_gb > 24.0:
        warnings.append(
            "Warning: estimated host V3 ADMM-GMRES state may exceed workstation RAM; "
            "lower gmres_restart, use a host with more RAM, or use a lower-memory solver."
        )
    if resident_device_mode and per_gpu_volume_state_gb + estimated_tigre_scratch_gb > 70.0:
        warnings.append("Warning: estimated per-GPU V3 state is large even for H100-class GPUs.")
    if per_gpu_volume_state_gb + estimated_tigre_scratch_gb > 20.0:
        warnings.append("Warning: estimated per-GPU V3 state may exceed RTX A5000 24 GiB headroom.")
    if normalized_residency_mode == "staged_tigre":
        warnings.append("staged_tigre uses stock TIGRE NumPy wrappers; it preserves TIGRE physics but is not strict GPU-resident.")
    return ZShardedMemoryPlan(
        volume_shape=volume_shape,
        detector_shape=detector_shape,
        projection_count=projection_count,
        projection_batch_size=projection_batch_size,
        shard_count=resolved_shards,
        gpu_count=gpu_count,
        residency_mode=normalized_residency_mode,
        gmres_restart=gmres_restart,
        host_volume_state_gb=float(host_volume_state_gb),
        per_gpu_volume_state_gb=float(per_gpu_volume_state_gb),
        projection_batch_gb=float(projection_batch_gb),
        full_projection_stack_gb=float(full_projection_stack_gb),
        staged_host_buffer_gb=float(staged_host_buffer_gb),
        estimated_tigre_scratch_gb=float(estimated_tigre_scratch_gb),
        recommended_shard_count=int(recommended),
        warnings=tuple(warnings),
    )


def _resolve_shard_count(shard_count: int | str, nz: int, gpu_count: int) -> int:
    if isinstance(shard_count, str) and str(shard_count).strip().lower() == "auto":
        return max(1, min(nz, gpu_count * max(1, math.ceil(nz / 128))))
    return max(1, min(nz, int(shard_count)))


def _normalize_residency_mode_name(value: str) -> str:
    normalized = str(value or "staged_tigre").strip().lower()
    if normalized in {"device", "device_tigre", "device_tigre_streamed", "streamed_device_tigre", "auto"}:
        return "device_tigre"
    if normalized in {"device_tigre_resident", "resident_device_tigre", "full_device_tigre"}:
        return "device_tigre_resident"
    if normalized in {"staged", "stock_tigre"}:
        return "staged_tigre"
    return normalized


def _is_resident_device_mode(value: str) -> bool:
    return _normalize_residency_mode_name(value) == "device_tigre_resident"


def _dtype_bytes(value: str) -> int:
    return int(_DTYPE_BYTES.get(str(value or "float32").strip().lower(), 4))
