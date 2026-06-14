from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Sequence

from .gpu_utils import resolve_gpu_selection


class GPUResidentRuntimeError(RuntimeError):
    """Raised when the GPU-resident solver cannot satisfy its residency contract."""


@dataclass(frozen=True)
class GPUDeviceInfo:
    logical_id: int
    name: str
    total_gb: float
    free_gb: float


@dataclass
class GPUResidentRuntime:
    cp: Any
    gpu_ids: tuple[int, ...]
    devices: tuple[Any, ...]
    device_infos: tuple[GPUDeviceInfo, ...]

    @property
    def primary_device(self):
        return self.devices[0]

    @property
    def uses_multiple_gpus(self) -> bool:
        return len(self.devices) > 1

    def synchronize(self) -> None:
        for device in self.devices:
            with device:
                self.cp.cuda.Stream.null.synchronize()

    def scalar_to_float(self, value: Any) -> float:
        get = getattr(value, "get", None)
        if callable(get):
            value = get()
        return float(value)

    def copy_slice_to_host(self, array: Any, axis: int, index: int):
        slicer = [slice(None)] * int(array.ndim)
        slicer[int(axis)] = int(index)
        return self.cp.asnumpy(array[tuple(slicer)])


def require_cupy():
    try:
        import cupy as cp
    except Exception as exc:  # pragma: no cover - depends on optional CuPy
        raise GPUResidentRuntimeError(
            "CuPy is required for solver=pdhg_gpu_resident. Install a CUDA-matched CuPy package, "
            "for example cupy-cuda12x, in the active TomoAnchor environment."
        ) from exc
    return cp


def create_gpu_runtime(
    gpus: str | Sequence[int] = "auto",
    *,
    min_free_vram_gb: float = 0.0,
    require_cuda: bool = True,
) -> GPUResidentRuntime:
    cp = require_cupy()
    try:
        device_count = int(cp.cuda.runtime.getDeviceCount())
    except Exception as exc:  # pragma: no cover - depends on CUDA runtime
        raise GPUResidentRuntimeError(
            "CUDA devices could not be enumerated for the GPU-resident solver. Check NVIDIA driver, CUDA runtime, "
            "and CUDA_VISIBLE_DEVICES."
        ) from exc
    if require_cuda and device_count <= 0:
        raise GPUResidentRuntimeError("No CUDA devices are visible to CuPy for solver=pdhg_gpu_resident.")

    selector = _selector_text(gpus)
    selection = resolve_gpu_selection(
        use_gpu=True,
        selector=selector,
        legacy_gpu_id=0,
        available_gpu_ids=tuple(range(device_count)),
    )
    gpu_ids = tuple(int(gpu_id) for gpu_id in selection.gpu_ids)
    if not gpu_ids:
        raise GPUResidentRuntimeError("GPU-resident PDHG requires at least one selected CUDA GPU.")

    devices = tuple(cp.cuda.Device(gpu_id) for gpu_id in gpu_ids)
    infos: list[GPUDeviceInfo] = []
    for gpu_id, device in zip(gpu_ids, devices):
        with device:
            free_bytes, total_bytes = cp.cuda.runtime.memGetInfo()
            props = cp.cuda.runtime.getDeviceProperties(device.id)
            raw_name = props.get("name", b"")
            if isinstance(raw_name, bytes):
                name = raw_name.decode(errors="replace")
            else:
                name = str(raw_name)
            free_gb = _bytes_to_gb(float(free_bytes))
            total_gb = _bytes_to_gb(float(total_bytes))
            if free_gb < float(min_free_vram_gb):
                raise GPUResidentRuntimeError(
                    f"GPU {gpu_id} has only {free_gb:.2f} GB free VRAM; "
                    f"{float(min_free_vram_gb):.2f} GB was required by gpu_pdhg.min_free_vram_gb."
                )
            cp.get_default_memory_pool().free_all_blocks()
            cp.get_default_pinned_memory_pool().free_all_blocks()
            infos.append(GPUDeviceInfo(gpu_id, name, total_gb, free_gb))
    return GPUResidentRuntime(cp=cp, gpu_ids=gpu_ids, devices=devices, device_infos=tuple(infos))


def runtime_report_lines(runtime: GPUResidentRuntime) -> list[str]:
    lines = [
        "GPU-resident runtime",
        "--------------------",
        f"CUDA_VISIBLE_DEVICES: {os.environ.get('CUDA_VISIBLE_DEVICES', '(not set)')}",
        "Selected CuPy logical GPUs: " + ", ".join(str(gpu_id) for gpu_id in runtime.gpu_ids),
    ]
    for info in runtime.device_infos:
        lines.append(
            f"GPU {info.logical_id}: {info.name}, free/total VRAM {info.free_gb:.2f}/{info.total_gb:.2f} GB"
        )
    return lines


def ensure_device_array(array: Any, *, cp: Any, dtype: str = "float32", name: str = "array"):
    if isinstance(array, cp.ndarray):
        return cp.asarray(array, dtype=getattr(cp, dtype))
    raise GPUResidentRuntimeError(
        f"{name} must already be a CuPy device array inside the resident solver loop. "
        "Large host-to-device transfers are only allowed during setup."
    )


def _selector_text(gpus: str | Sequence[int]) -> str:
    if isinstance(gpus, str):
        return gpus
    values = [str(int(value)) for value in gpus]
    return ",".join(values) if values else "auto"


def _bytes_to_gb(num_bytes: float) -> float:
    return float(num_bytes) / 1024.0**3
