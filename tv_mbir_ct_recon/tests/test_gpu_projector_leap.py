from __future__ import annotations

import inspect

import numpy as np
import pytest

from src.config import AppConfig
from src.geometry_tigre import GeometryParams
from src.gpu_projector_leap import (
    LeapProjectorUnavailable,
    LeapTorchConeBeamProjectorBackend,
    check_leap_torch_support,
    cupy_to_torch_view,
    leap_conebeam_geometry_from_tomoanchor,
    leap_modular_geometry_from_tomoanchor,
    require_leap_projector_adjointness,
    require_leap_torch,
    run_leap_adjointness,
)
from src.pipeline import execute_pipeline


def _params(**overrides) -> GeometryParams:
    values = {
        "source_detector_distance_mm": 120.0,
        "source_origin_distance_mm": 80.0,
        "detector_pixel_size_mm": (1.5, 2.0),
        "detector_pixels": (6, 8),
        "voxel_size_mm": (1.0, 1.0, 1.0),
        "volume_voxels": (4, 5, 6),
        "detector_offset_pixels": (0.0, 0.0),
        "origin_offset_mm": (0.0, 0.0, 0.0),
        "center_offset_pixels": 0.0,
        "center_shift_sign": 1.0,
        "use_center_correction": False,
        "center_offset_method": "detector_offset",
    }
    values.update(overrides)
    return GeometryParams(**values)


def _leap_or_skip():
    try:
        return require_leap_torch(0)
    except LeapProjectorUnavailable as exc:
        pytest.skip(str(exc))


def test_leap_modular_geometry_zero_offset_uses_tomoanchor_vectors() -> None:
    params = _params()
    angles = np.asarray([0.0, np.pi / 2.0], dtype=np.float32)

    spec = leap_modular_geometry_from_tomoanchor(params, angles)

    assert spec.detector_shape == (6, 8)
    assert spec.volume_shape_zyx == (4, 5, 6)
    assert spec.volume_shape_xyz == (6, 5, 4)
    np.testing.assert_allclose(spec.source_positions[0], [0.0, -80.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(spec.detector_centers[0], [0.0, 40.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(spec.col_vectors[0], [1.0, 0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(spec.row_vectors[0], [0.0, 0.0, 1.0], atol=1e-6)
    np.testing.assert_allclose(spec.source_positions[1], [80.0, 0.0, 0.0], atol=1e-5)
    np.testing.assert_allclose(spec.detector_centers[1], [-40.0, 0.0, 0.0], atol=1e-5)


def test_leap_geometry_applies_detector_offsets_and_center_correction() -> None:
    params = _params(
        detector_offset_pixels=(2.0, -3.0),
        center_offset_pixels=4.0,
        center_shift_sign=1.0,
        use_center_correction=True,
    )
    angles = np.asarray([0.0], dtype=np.float32)

    modular = leap_modular_geometry_from_tomoanchor(params, angles)
    cone = leap_conebeam_geometry_from_tomoanchor(params, angles)

    # off_v = 2 * 1.5 = 3 mm; off_u = (-3 + 4) * 2 = 2 mm.
    np.testing.assert_allclose(modular.detector_centers[0], [2.0, 40.0, 3.0], atol=1e-6)
    assert cone.center_row == pytest.approx((6 - 1) / 2.0 - 2.0)
    assert cone.center_col == pytest.approx((8 - 1) / 2.0 - 1.0)


def test_leap_geometry_rejects_anisotropic_xy_voxels_until_validated() -> None:
    params = _params(voxel_size_mm=(1.0, 1.25, 1.0))

    with pytest.raises(LeapProjectorUnavailable, match="anisotropic in-plane voxels"):
        leap_modular_geometry_from_tomoanchor(params, np.asarray([0.0], dtype=np.float32))


def test_gpu_pdhg_keeps_leap_available_but_not_default() -> None:
    cfg = AppConfig.from_dict({"mbir": {"solver": "pdhg_gpu_resident"}, "gpu_pdhg": {}})

    assert cfg.gpu_pdhg.projector_backend == "matched_voxel"
    assert cfg.gpu_pdhg.leap_geometry_mode == "modular"
    assert cfg.gpu_pdhg.require_projector_adjointness is True
    assert cfg.gpu_pdhg.allow_experimental_projector is False


def test_pipeline_has_leap_backend_selection_and_astra_rejection() -> None:
    source = inspect.getsource(execute_pipeline)

    assert "LeapTorchConeBeamProjectorBackend" in source
    assert "require_leap_projector_adjointness" in source
    assert "ASTRA has been removed as a production projector backend" in source


def test_leap_backend_methods_do_not_use_full_cpu_staging() -> None:
    source = inspect.getsource(LeapTorchConeBeamProjectorBackend.forward_batch)
    source += inspect.getsource(LeapTorchConeBeamProjectorBackend.backproject_batch)

    assert ".cpu(" not in source
    assert ".numpy(" not in source
    assert "asnumpy" not in source


def test_require_leap_torch_reports_missing_optional_dependencies_cleanly() -> None:
    try:
        lines = check_leap_torch_support(0)
    except LeapProjectorUnavailable as exc:
        assert "leap_torch" in str(exc) or "PyTorch" in str(exc) or "LEAP" in str(exc)
    else:
        assert any("LEAP" in line for line in lines)


def test_cupy_to_torch_view_is_zero_copy_when_torch_cuda_is_available() -> None:
    capability = _leap_or_skip()
    cp = pytest.importorskip("cupy")
    x = cp.arange(8, dtype=cp.float32)

    tensor = cupy_to_torch_view(x, capability.torch)
    tensor.add_(1.0)

    np.testing.assert_allclose(cp.asnumpy(x), np.arange(1, 9, dtype=np.float32))


def test_leap_backend_adjointness_guard_when_leap_is_installed() -> None:
    capability = _leap_or_skip()
    cp = pytest.importorskip("cupy")
    params = _params(detector_pixels=(8, 8), volume_voxels=(8, 8, 8), detector_pixel_size_mm=(1.0, 1.0))
    angles = np.linspace(0.0, np.pi, 3, endpoint=False, dtype=np.float32)
    backend = LeapTorchConeBeamProjectorBackend(params, angles, cp=cp, gpu_index=capability.gpu_index)
    try:
        report = run_leap_adjointness(backend, trials=2)

        if report.passes(1.0e-2):
            require_leap_projector_adjointness(
                backend,
                max_relative_error=1.0e-2,
                allow_experimental=False,
                trials=2,
            )
        else:
            with pytest.raises(LeapProjectorUnavailable, match="failed matched-adjoint calibration"):
                require_leap_projector_adjointness(
                    backend,
                    max_relative_error=1.0e-2,
                    allow_experimental=False,
                    trials=2,
                )
            experimental_report = require_leap_projector_adjointness(
                backend,
                max_relative_error=1.0e-2,
                allow_experimental=True,
                trials=2,
            )
            assert experimental_report.max_relative_error == pytest.approx(report.max_relative_error)
    finally:
        backend.close()
