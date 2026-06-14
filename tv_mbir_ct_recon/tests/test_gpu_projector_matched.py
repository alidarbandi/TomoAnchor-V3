from __future__ import annotations

import inspect

import numpy as np
import pytest

from src.config import AppConfig
from src.geometry_tigre import GeometryParams
from src.gpu_projector_matched import MatchedVoxelConeBeamProjectorBackend, run_matched_voxel_adjointness
from src.pipeline import execute_pipeline


def _params(**overrides) -> GeometryParams:
    values = {
        "source_detector_distance_mm": 120.0,
        "source_origin_distance_mm": 80.0,
        "detector_pixel_size_mm": (1.0, 1.0),
        "detector_pixels": (16, 16),
        "voxel_size_mm": (1.0, 1.0, 1.0),
        "volume_voxels": (12, 12, 12),
        "detector_offset_pixels": (0.0, 0.0),
        "origin_offset_mm": (0.0, 0.0, 0.0),
        "center_offset_pixels": 0.0,
        "center_shift_sign": 1.0,
        "use_center_correction": False,
        "center_offset_method": "detector_offset",
    }
    values.update(overrides)
    return GeometryParams(**values)


def _cupy_or_skip():
    return pytest.importorskip("cupy")


def test_gpu_pdhg_default_backend_is_matched_voxel() -> None:
    cfg = AppConfig.from_dict({"mbir": {"solver": "pdhg_gpu_resident"}, "gpu_pdhg": {}})

    assert cfg.gpu_pdhg.projector_backend == "matched_voxel"
    assert cfg.gpu_pdhg.require_projector_adjointness is True
    assert cfg.gpu_pdhg.allow_experimental_projector is False


def test_pipeline_has_matched_voxel_backend_selection() -> None:
    source = inspect.getsource(execute_pipeline)

    assert "MatchedVoxelConeBeamProjectorBackend" in source
    assert "matched_voxel" in source


def test_matched_voxel_projector_adjointness_small_gpu() -> None:
    cp = _cupy_or_skip()
    params = _params()
    angles = np.linspace(0.0, np.pi, 5, endpoint=False, dtype=np.float32)
    backend = MatchedVoxelConeBeamProjectorBackend(params, angles, cp=cp)
    try:
        report = run_matched_voxel_adjointness(backend, trials=3)
    finally:
        backend.close()

    assert report.max_relative_error < 1.0e-4


def test_matched_voxel_projector_batch_invariance() -> None:
    cp = _cupy_or_skip()
    rng = np.random.default_rng(5)
    params = _params()
    angles = np.linspace(0.0, np.pi, 6, endpoint=False, dtype=np.float32)
    backend = MatchedVoxelConeBeamProjectorBackend(params, angles, cp=cp)
    try:
        x_dev = cp.asarray(rng.standard_normal(backend.volume_shape).astype(np.float32))
        q_dev = cp.asarray(rng.standard_normal(backend.projection_shape).astype(np.float32))

        full_y = cp.zeros(backend.projection_shape, dtype=cp.float32)
        batched_y = cp.zeros_like(full_y)
        backend.forward_batch(x_dev, slice(0, backend.projection_shape[0]), full_y)
        for start in range(0, backend.projection_shape[0], 2):
            stop = min(start + 2, backend.projection_shape[0])
            backend.forward_batch(x_dev, slice(start, stop), batched_y[start:stop])

        full_g = cp.zeros(backend.volume_shape, dtype=cp.float32)
        batched_g = cp.zeros_like(full_g)
        backend.backproject_batch(q_dev, slice(0, backend.projection_shape[0]), full_g, accumulate=False)
        for start in range(0, backend.projection_shape[0], 2):
            stop = min(start + 2, backend.projection_shape[0])
            backend.backproject_batch(q_dev[start:stop], slice(start, stop), batched_g, accumulate=True)
    finally:
        backend.close()

    assert float(cp.max(cp.abs(full_y - batched_y)).get()) < 1.0e-5
    assert float(cp.max(cp.abs(full_g - batched_g)).get()) < 1.0e-5


def test_matched_voxel_projector_tiny_voxel_scale_is_not_collapsed() -> None:
    cp = _cupy_or_skip()
    params = _params(
        detector_pixel_size_mm=(1.0, 1.0),
        voxel_size_mm=(0.01, 0.01, 0.01),
        volume_voxels=(12, 12, 12),
    )
    backend = MatchedVoxelConeBeamProjectorBackend(params, np.asarray([0.0], dtype=np.float32), cp=cp)
    try:
        x_dev = cp.ones(backend.volume_shape, dtype=cp.float32)
        y_dev = cp.zeros(backend.projection_shape, dtype=cp.float32)
        backend.forward_batch(x_dev, slice(0, 1), y_dev)
        peak = float(cp.max(y_dev).get())
    finally:
        backend.close()

    assert peak > 0.1


def test_matched_voxel_projector_uses_tigre_in_plane_angle_convention() -> None:
    cp = _cupy_or_skip()
    params = _params(
        detector_pixels=(33, 33),
        volume_voxels=(17, 17, 17),
        detector_pixel_size_mm=(1.0, 1.0),
    )
    angles = np.asarray([0.0, np.pi / 2.0], dtype=np.float32)
    backend = MatchedVoxelConeBeamProjectorBackend(params, angles, cp=cp)

    def peak_for(point: tuple[int, int, int], angle_index: int) -> tuple[int, int]:
        x = np.zeros(backend.volume_shape, dtype=np.float32)
        x[point] = 1.0
        y_dev = cp.zeros((1, backend.projection_shape[1], backend.projection_shape[2]), dtype=cp.float32)
        backend.forward_batch(cp.asarray(x), [angle_index], y_dev)
        peak = int(cp.argmax(y_dev[0]).get())
        row = peak // backend.projection_shape[2]
        col = peak % backend.projection_shape[2]
        return row, col

    try:
        center = peak_for((8, 8, 8), 0)
        plus_x_at_0 = peak_for((8, 8, 11), 0)
        plus_y_at_0 = peak_for((8, 11, 8), 0)
        plus_x_at_90 = peak_for((8, 8, 11), 1)
        plus_y_at_90 = peak_for((8, 11, 8), 1)
    finally:
        backend.close()

    assert abs(plus_x_at_0[1] - center[1]) <= 1
    assert plus_y_at_0[1] > center[1]
    assert plus_x_at_90[1] < center[1]
    assert abs(plus_y_at_90[1] - center[1]) <= 1


def test_matched_voxel_projector_methods_do_not_use_full_cpu_staging() -> None:
    source = inspect.getsource(MatchedVoxelConeBeamProjectorBackend.forward_batch)
    source += inspect.getsource(MatchedVoxelConeBeamProjectorBackend.backproject_batch)

    assert ".cpu(" not in source
    assert ".numpy(" not in source
    assert "asnumpy" not in source
