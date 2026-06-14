from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .io_utils import save_image


def copy_preview_slice(volume_dev: Any, *, axis: int = 0, index: int | None = None):
    cp = _cupy_for_array(volume_dev)
    axis = int(axis)
    if axis < 0 or axis >= int(volume_dev.ndim):
        raise ValueError(f"Preview axis {axis} is outside volume ndim {volume_dev.ndim}.")
    size = int(volume_dev.shape[axis])
    if index is None:
        index = size // 2
    index = min(max(0, int(index)), max(0, size - 1))
    slicer = [slice(None)] * int(volume_dev.ndim)
    slicer[axis] = index
    return cp.asnumpy(volume_dev[tuple(slicer)])


def save_gpu_checkpoint(volume_dev: Any, folder: str | Path, stem: str, *, save_tif_preview: bool = True) -> Path:
    cp = _cupy_for_array(volume_dev)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{stem}.npy"
    with path.open("wb") as handle:
        np.save(handle, cp.asnumpy(volume_dev).astype(np.float32, copy=False))
    if save_tif_preview:
        save_image(folder / f"{stem}_preview.tif", copy_preview_slice(volume_dev))
    return path


def _cupy_for_array(array: Any):
    module = type(array).__module__.split(".")[0]
    if module != "cupy":
        raise TypeError("Expected a CuPy device array for GPU checkpoint/preview helpers.")
    import cupy as cp

    return cp
