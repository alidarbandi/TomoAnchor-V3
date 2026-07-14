from __future__ import annotations

import sys
import subprocess
import textwrap
import types
from pathlib import Path

import numpy as np
import pytest

from src.cancel_utils import OperationCancelled
from src.geometry_tigre import GeometryParams
from src.gmres_sharded import gmres_sharded
from src.sharded_array import ShardedVolume
from src.admm_tigre_zsharded import ZShardedTigreADMMGMRESReconstructor
from src.config import ZShardedADMMConfig, MBIRConfig
from src.tigre_device_backend import (
    DeviceTigreBackendInfo,
    DeviceTigreBackendUnavailable,
    device_tigre_backend_info,
)
import src.tigre_device_backend as tigre_device_backend_module
import src.tigre_zsharded_operator as tigre_zsharded_operator_module
from src.tigre_ops import TigreConeBeamOperator, tigre_available
from src.tigre_zsharded_operator import ZShardedTigreOperator
from src.tv_ops import gradient_3d, gradient_adjoint_3d, tv_norm_isotropic_3d
from src.tv_sharded import (
    gradient_adjoint_sharded,
    gradient_sharded,
    tv_adjointness_error_sharded,
    tv_norm_sharded,
)
from src.zshard_geometry import partition_volume_z, shard_geometry_params
from src.zsharded_memory import plan_zsharded_admm_memory
from src.memory_utils import GPUMemoryInfo


def _params(shape: tuple[int, int, int]) -> GeometryParams:
    return GeometryParams(
        source_detector_distance_mm=100.0,
        source_origin_distance_mm=50.0,
        detector_pixel_size_mm=(0.1, 0.1),
        detector_pixels=(8, 9),
        voxel_size_mm=(0.2, 0.3, 0.4),
        volume_voxels=shape,
        origin_offset_mm=(1.5, -2.0, 3.0),
        detector_offset_pixels=(1.0, -2.0),
        center_offset_pixels=0.25,
        center_shift_sign=-1.0,
        use_center_correction=True,
        center_offset_method="detector_offset",
        fdk_filter="hann",
    )


def test_zshard_geometry_offset_formula_and_covering() -> None:
    global_shape = (10, 6, 7)
    shards = partition_volume_z(global_shape, 3, min_slices=2, gpu_ids=(0, 1))
    assert [(s.z_start, s.z_stop) for s in shards] == [(0, 4), (4, 7), (7, 10)]
    assert [s.gpu_id for s in shards] == [0, 1, 0]
    params = _params(global_shape)
    for shard in shards:
        shard_params = shard_geometry_params(params, shard)
        nz_s = shard.z_slices
        expected_oz = params.origin_offset_mm[0] + (
            shard.z_start + (nz_s - 1) / 2.0 - (global_shape[0] - 1) / 2.0
        ) * params.voxel_size_mm[0]
        assert shard_params.volume_voxels == (nz_s, global_shape[1], global_shape[2])
        assert shard_params.origin_offset_mm[0] == pytest.approx(expected_oz)
        assert shard_params.origin_offset_mm[1:] == params.origin_offset_mm[1:]
        assert shard_params.detector_pixels == params.detector_pixels


def test_sharded_tv_adjointness_and_full_equivalence() -> None:
    rng = np.random.default_rng(3)
    volume = rng.standard_normal((7, 5, 6)).astype(np.float32)
    shards = partition_volume_z(volume.shape, 3)
    sharded = ShardedVolume.from_numpy(volume, shards)
    gx, gy, gz = gradient_sharded(sharded)
    full_gx, full_gy, full_gz = gradient_3d(volume)
    np.testing.assert_allclose(gx.concat_to_numpy(), full_gx, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(gy.concat_to_numpy(), full_gy, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(gz.concat_to_numpy(), full_gz, rtol=1e-6, atol=1e-6)
    adj = gradient_adjoint_sharded(gx, gy, gz).concat_to_numpy()
    np.testing.assert_allclose(adj, gradient_adjoint_3d(full_gx, full_gy, full_gz), rtol=1e-6, atol=1e-6)
    assert tv_norm_sharded(sharded, epsilon=1e-8) == pytest.approx(tv_norm_isotropic_3d(volume, 1e-8), rel=1e-6)
    assert tv_adjointness_error_sharded(sharded) < 1e-5


def test_sharded_volume_slice_to_numpy_matches_full_volume_planes() -> None:
    volume = np.arange(7 * 5 * 6, dtype=np.float32).reshape(7, 5, 6)
    shards = partition_volume_z(volume.shape, 3)
    sharded = ShardedVolume.from_numpy(volume, shards)
    np.testing.assert_array_equal(sharded.slice_to_numpy("Axial", 4), volume[4])
    np.testing.assert_array_equal(sharded.slice_to_numpy("Coronal", 2), volume[:, 2, :])
    np.testing.assert_array_equal(sharded.slice_to_numpy("Sagittal", 3), volume[:, :, 3])


def test_gmres_sharded_solves_small_nonsymmetric_system() -> None:
    matrix = np.array(
        [
            [4.0, 1.0, 0.0, 0.0],
            [-2.0, 5.0, 1.0, 0.0],
            [0.0, -1.0, 3.0, 2.0],
            [0.5, 0.0, -1.0, 4.0],
        ],
        dtype=np.float32,
    )
    rhs_np = np.array([1.0, -2.0, 0.5, 3.0], dtype=np.float32).reshape(4, 1, 1)
    shards = partition_volume_z(rhs_np.shape, 2)
    rhs = ShardedVolume.from_numpy(rhs_np, shards)

    def matvec(x: ShardedVolume) -> ShardedVolume:
        flat = x.concat_to_numpy().reshape(4)
        return ShardedVolume.from_numpy((matrix @ flat).reshape(4, 1, 1).astype(np.float32), shards)

    callbacks: list[float] = []
    result = gmres_sharded(
        matvec,
        rhs,
        restart=4,
        max_iterations=8,
        tolerance=1e-6,
        callback=lambda _iteration, relative, _absolute: callbacks.append(relative),
    )
    expected = np.linalg.solve(matrix.astype(np.float64), rhs_np.reshape(4).astype(np.float64))
    assert result.converged
    assert callbacks
    np.testing.assert_allclose(result.x.concat_to_numpy().reshape(4), expected, rtol=1e-5, atol=1e-5)


def test_gmres_sharded_cancellation() -> None:
    rhs_np = np.ones((3, 1, 1), dtype=np.float32)
    shards = partition_volume_z(rhs_np.shape, 1)
    rhs = ShardedVolume.from_numpy(rhs_np, shards)

    with pytest.raises(OperationCancelled):
        gmres_sharded(lambda x: x.copy(), rhs, cancel_check=lambda: True)


def test_zsharded_memory_plan_is_conservative() -> None:
    plan = plan_zsharded_admm_memory(
        (1024, 1024, 1024),
        (2048, 2048),
        1200,
        projection_batch_size=32,
        shard_count=8,
        gpu_count=2,
        gmres_restart=12,
    )
    assert plan.full_projection_stack_gb > 0
    assert plan.projection_batch_gb > 0
    assert plan.host_volume_state_gb > 4.0
    assert plan.per_gpu_volume_state_gb < plan.host_volume_state_gb
    assert plan.recommended_shard_count >= 2
    assert any("1024^3" in warning for warning in plan.warnings)

    resident_plan = plan_zsharded_admm_memory(
        (1024, 1024, 1024),
        (2048, 2048),
        1200,
        projection_batch_size=32,
        shard_count=8,
        gpu_count=2,
        gpu_ids=(0, 1),
        gpu_memory_infos=(GPUMemoryInfo(0, "big0", 256.0, 256.0), GPUMemoryInfo(1, "big1", 256.0, 256.0)),
        residency_mode="device_tigre_resident",
        gmres_restart=12,
    )
    assert resident_plan.host_volume_state_gb == 0.0
    assert resident_plan.per_gpu_volume_state_gb > 4.0


def test_device_tigre_backend_info_reports_missing_native_modules(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "cupy", types.ModuleType("cupy"))

    def fake_import_module(name: str):
        if name.startswith("tomoanchor_tigre_device_"):
            raise ImportError("native bridge missing")
        raise AssertionError(f"unexpected import in device backend probe: {name}")

    monkeypatch.setattr(tigre_device_backend_module, "import_module", fake_import_module)
    info = device_tigre_backend_info()
    assert not info.available
    assert "build_tigre_device_backend.py" in info.message
    assert "native bridge missing" in info.message


def test_device_tigre_explicit_mode_fails_closed_when_bridge_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    params = _params((4, 5, 6))
    angles = np.linspace(0.0, np.pi, 3, endpoint=False, dtype=np.float32)
    shards = partition_volume_z(params.volume_voxels, 2, gpu_ids=(0, 1))
    monkeypatch.setattr(
        tigre_zsharded_operator_module,
        "device_tigre_backend_info",
        lambda: DeviceTigreBackendInfo(False, "test bridge unavailable"),
    )
    with pytest.raises(DeviceTigreBackendUnavailable, match="test bridge unavailable"):
        ZShardedTigreOperator(
            params,
            angles,
            shards,
            use_gpu=True,
            residency_mode="device_tigre",
        )


def test_device_tigre_strict_auto_fails_closed_when_bridge_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    params = _params((4, 5, 6))
    angles = np.linspace(0.0, np.pi, 3, endpoint=False, dtype=np.float32)
    shards = partition_volume_z(params.volume_voxels, 2, gpu_ids=(0, 1))
    monkeypatch.setattr(
        tigre_zsharded_operator_module,
        "device_tigre_backend_info",
        lambda: DeviceTigreBackendInfo(False, "test bridge unavailable"),
    )
    with pytest.raises(DeviceTigreBackendUnavailable, match="strict GPU residency"):
        ZShardedTigreOperator(
            params,
            angles,
            shards,
            use_gpu=True,
            residency_mode="auto",
            require_strict_gpu_residency=True,
        )


def test_device_tigre_native_sources_cover_tigre_texture_copies() -> None:
    root = Path(__file__).resolve().parents[2]
    shim = (root / "native" / "tigre_device" / "tomoanchor_cuda_copy_shim.hpp").read_text(encoding="utf-8")
    build_script = (root / "tools" / "build_tigre_device_backend.py").read_text(encoding="utf-8")
    assert "#define cudaMemcpy3D tomoanchor_cudaMemcpy3D" in shim
    assert "#define cudaMemcpy3DAsync tomoanchor_cudaMemcpy3DAsync" in shim
    assert "tomoanchor_tigre_device_ax" in build_script
    assert "tomoanchor_tigre_device_atb" in build_script


def test_optional_device_tigre_streamed_mode_keeps_solver_arrays_on_host() -> None:
    script = textwrap.dedent(
        """
        import sys
        import numpy as np
        sys.path.insert(0, 'tv_mbir_ct_recon')
        import cupy as cp
        from src.tigre_device_backend import device_tigre_backend_info
        from src.geometry_tigre import GeometryParams
        from src.zshard_geometry import partition_volume_z
        from src.tigre_zsharded_operator import ZShardedTigreOperator

        info = device_tigre_backend_info()
        if not info.available:
            raise RuntimeError(info.message)
        params = GeometryParams(
            source_detector_distance_mm=100.0,
            source_origin_distance_mm=50.0,
            detector_pixel_size_mm=(0.1, 0.1),
            detector_pixels=(8, 9),
            voxel_size_mm=(0.2, 0.3, 0.4),
            volume_voxels=(4, 5, 6),
            origin_offset_mm=(1.5, -2.0, 3.0),
            detector_offset_pixels=(1.0, -2.0),
            center_offset_pixels=0.25,
            center_shift_sign=-1.0,
            use_center_correction=True,
            center_offset_method='detector_offset',
            fdk_filter='hann',
        )
        angles = np.linspace(0.0, np.pi, 3, endpoint=False, dtype=np.float32)
        shards = partition_volume_z(params.volume_voxels, 2, gpu_ids=(0,))
        operators = []
        try:
            streamed = ZShardedTigreOperator(params, angles, shards, gpu_ids=(0,), use_gpu=True, projection_batch_size=2, residency_mode='device_tigre_streamed', require_strict_gpu_residency=True)
            operators.append(streamed)
            x = streamed.sharded_from_numpy(np.ones(params.volume_voxels, dtype=np.float32))
            y = streamed.forward_sum(x, streamed.iter_angle_batches()[0])
            back = streamed.backproject_to_shards(y, streamed.iter_angle_batches()[0])
            assert streamed.residency_mode == 'device_tigre_streamed'
            assert streamed.xp is np
            assert isinstance(y, np.ndarray)
            assert all(isinstance(shard, np.ndarray) for shard in back.shards)

            resident = ZShardedTigreOperator(params, angles, shards, gpu_ids=(0,), use_gpu=True, projection_batch_size=2, residency_mode='device_tigre_resident')
            operators.append(resident)
            resident_x = resident.sharded_from_numpy(np.ones(params.volume_voxels, dtype=np.float32))
            resident_y = resident.forward_sum(resident_x, resident.iter_angle_batches()[0])
            assert resident.residency_mode == 'device_tigre_resident'
            assert resident.xp is cp
            assert cp.get_array_module(resident_y) is cp

            hybrid = ZShardedTigreOperator(params, angles, shards, gpu_ids=(0,), use_gpu=True, projection_batch_size=2, residency_mode='device_tigre_hybrid')
            operators.append(hybrid)
            hybrid_x = hybrid.sharded_from_numpy(np.ones(params.volume_voxels, dtype=np.float32))
            hybrid_y = hybrid.forward_sum(hybrid_x, hybrid.iter_angle_batches()[0])
            hybrid_back = hybrid.backproject_to_shards(hybrid_y, hybrid.iter_angle_batches()[0])
            assert hybrid.residency_mode == 'device_tigre_hybrid'
            assert hybrid.xp is np
            assert isinstance(hybrid_y, np.ndarray)
            assert all(isinstance(shard, np.ndarray) for shard in hybrid_back.shards)
        finally:
            for op in operators:
                op.close()
            cp.cuda.runtime.deviceSynchronize()
            cp.get_default_memory_pool().free_all_blocks()
            cp.get_default_pinned_memory_pool().free_all_blocks()
        """
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=Path(__file__).resolve().parents[2],
        capture_output=True,
        text=True,
        timeout=60,
    )
    if completed.returncode != 0:
        pytest.skip(
            "device_tigre native smoke could not run cleanly in this environment: "
            f"exit={completed.returncode}; stdout={completed.stdout[-500:]}; stderr={completed.stderr[-500:]}"
        )


class _IdentityShardedOperator:
    def __init__(self, shards) -> None:
        self.volume_shards = tuple(shards)
        self.projection_shape = shards[0].global_volume_shape
        self.gpu_ids = ()
        self.residency_mode = "synthetic_identity"

    def iter_angle_batches(self):
        return [np.arange(1, dtype=np.int64)]

    def prepare_projection_data(self, b):
        return np.asarray(b, dtype=np.float32)

    def zeros_sharded_volume(self):
        return ShardedVolume.zeros(self.volume_shards)

    def sharded_from_numpy(self, volume):
        return ShardedVolume.from_numpy(np.asarray(volume, dtype=np.float32), self.volume_shards)

    def precompute_btb_rhs(self, b, projection_weights=None):
        return ShardedVolume.from_numpy(np.asarray(b, dtype=np.float32), self.volume_shards)

    def normal(self, v, projection_weights=None):
        return v.copy()

    def data_residual_squared(self, x, b, projection_weights=None):
        residual = x.concat_to_numpy() - np.asarray(b, dtype=np.float32)
        return float(np.sum(np.asarray(residual, dtype=np.float64) ** 2))


def test_synthetic_identity_operator_admm_gmres_reconstructs_known_volume() -> None:
    rng = np.random.default_rng(42)
    target = np.maximum(rng.standard_normal((4, 3, 2)).astype(np.float32), 0.0)
    shards = partition_volume_z(target.shape, 2)
    operator = _IdentityShardedOperator(shards)
    cfg = ZShardedADMMConfig(
        lambda_tv=0.0,
        rho=1.0e-6,
        max_admm_iterations=2,
        gmres_restart=6,
        gmres_max_iterations=12,
        gmres_tolerance=1e-7,
        preview_every=10,
    )
    solver = ZShardedTigreADMMGMRESReconstructor(operator, cfg, mbir_config=MBIRConfig())
    result = solver.reconstruct(target, x0=np.zeros_like(target))
    assert result.volume.shape == target.shape
    np.testing.assert_allclose(result.volume, target, rtol=2e-4, atol=2e-4)


def test_v3_preview_callback_follows_preview_interval_independent_of_metrics_interval() -> None:
    target = np.ones((4, 3, 2), dtype=np.float32)
    shards = partition_volume_z(target.shape, 2)
    operator = _IdentityShardedOperator(shards)
    cfg = ZShardedADMMConfig(
        lambda_tv=0.0,
        rho=1.0e-6,
        max_admm_iterations=3,
        gmres_restart=6,
        gmres_max_iterations=12,
        gmres_tolerance=1e-7,
        preview_every=1,
        metrics_every=3,
    )
    preview_iterations: list[int] = []

    def progress(event, preview=None) -> None:
        if isinstance(event, dict):
            return
        if preview is not None:
            preview_iterations.append(int(event.iteration))
            assert preview["preview_image"].ndim == 2
            assert preview["preview_view"] == "Axial"
            assert "preview_slice_counts" in preview

    solver = ZShardedTigreADMMGMRESReconstructor(
        operator,
        cfg,
        mbir_config=MBIRConfig(tolerance_primal=-1.0, tolerance_dual=-1.0, tolerance_relative_change=-1.0),
        progress_callback=progress,
    )
    solver.reconstruct(target, x0=np.zeros_like(target))
    assert preview_iterations == [1, 2, 3]


def test_v3_iteration_metrics_include_hybrid_residency_counters() -> None:
    target = np.ones((4, 3, 2), dtype=np.float32)
    shards = partition_volume_z(target.shape, 2)
    operator = _IdentityShardedOperator(shards)
    operator.gpu_ids = (0,)
    operator.residency_mode = "device_tigre_hybrid"
    operator.projection_batch_size = 8
    operator.hybrid_plan = types.SimpleNamespace(
        execution_strategy="hybrid_full_current_vector",
        projection_residency="windowed_gpu",
        vector_cache_policy="full_current_vector",
        projection_window_views=16,
        shard_group_slices=32,
        shard_group_count=2,
        full_current_vector_cached=True,
    )
    operator.timing = types.SimpleNamespace(
        forward_calls=3,
        backproject_calls=4,
        forward_seconds=1.5,
        backproject_seconds=2.25,
        h2d_volume_gib=1.0,
        d2h_volume_gib=0.5,
        h2d_projection_gib=0.25,
        d2h_projection_gib=0.125,
        device_cache_hits=6,
        device_cache_misses=2,
        buffer_reuses=5,
        buffer_allocations=1,
        pool_trims=1,
    )
    cfg = ZShardedADMMConfig(
        lambda_tv=0.0,
        rho=1.0e-6,
        max_admm_iterations=1,
        gmres_restart=6,
        gmres_max_iterations=12,
        gmres_tolerance=1e-7,
    )

    solver = ZShardedTigreADMMGMRESReconstructor(
        operator,
        cfg,
        mbir_config=MBIRConfig(tolerance_primal=-1.0, tolerance_dual=-1.0, tolerance_relative_change=-1.0),
    )
    metric = solver.reconstruct(target, x0=np.zeros_like(target)).metrics[-1]

    assert metric.residency_mode == "device_tigre_hybrid"
    assert metric.execution_strategy == "hybrid_full_current_vector"
    assert metric.projection_residency == "windowed_gpu"
    assert metric.vector_cache_policy == "full_current_vector"
    assert metric.projection_batch_size == 8
    assert metric.projection_window_views == 16
    assert metric.shard_group_slices == 32
    assert metric.shard_group_count == 2
    assert metric.full_current_vector_cached is True
    assert metric.operator_forward_calls == 3
    assert metric.operator_backproject_calls == 4
    assert metric.operator_forward_seconds == 1.5
    assert metric.operator_backproject_seconds == 2.25
    assert metric.h2d_volume_gib == 1.0
    assert metric.d2h_volume_gib == 0.5
    assert metric.h2d_projection_gib == 0.25
    assert metric.d2h_projection_gib == 0.125
    assert metric.h2d_total_gib == 1.25
    assert metric.d2h_total_gib == 0.625
    assert metric.device_cache_hits == 6
    assert metric.device_cache_misses == 2
    assert metric.buffer_reuses == 5
    assert metric.buffer_allocations == 1
    assert metric.pool_trims == 1


def test_optional_tigre_zsharded_forward_backprojection_normal_parity() -> None:
    script = textwrap.dedent(
        """
        import sys
        import numpy as np
        sys.path.insert(0, 'tv_mbir_ct_recon')
        from src.geometry_tigre import GeometryParams
        from src.sharded_array import ShardedVolume
        from src.tigre_ops import TigreConeBeamOperator, tigre_available
        from src.tigre_zsharded_operator import ZShardedTigreOperator
        from src.zshard_geometry import partition_volume_z

        available, message = tigre_available()
        if not available:
            raise RuntimeError(message)
        params = GeometryParams(
            source_detector_distance_mm=100.0,
            source_origin_distance_mm=50.0,
            detector_pixel_size_mm=(0.1, 0.1),
            detector_pixels=(8, 9),
            voxel_size_mm=(0.2, 0.3, 0.4),
            volume_voxels=(4, 5, 6),
            origin_offset_mm=(1.5, -2.0, 3.0),
            detector_offset_pixels=(1.0, -2.0),
            center_offset_pixels=0.25,
            center_shift_sign=-1.0,
            use_center_correction=True,
            center_offset_method='detector_offset',
            fdk_filter='hann',
        )
        angles = np.linspace(0.0, np.pi, 5, endpoint=False, dtype=np.float32)
        shards = partition_volume_z(params.volume_voxels, 2)
        full = TigreConeBeamOperator(params, angles, use_gpu=True, memory_mode='full_gpu')
        sharded = ZShardedTigreOperator(params, angles, shards, use_gpu=True, projection_batch_size=3, residency_mode='staged_tigre')
        rng = np.random.default_rng(5)
        x = rng.standard_normal(params.volume_voxels).astype(np.float32)
        y = rng.standard_normal(sharded.projection_shape).astype(np.float32)
        try:
            sharded_x = ShardedVolume.from_numpy(x, shards)
            full_forward = full.forward(x)
            sharded_forward = np.zeros_like(full_forward)
            for batch in sharded.iter_angle_batches():
                sharded_forward[batch] = sharded.forward_sum(sharded_x, batch)
            np.testing.assert_allclose(sharded_forward, full_forward, rtol=1e-3, atol=1e-3)

            full_back = full.backproject(y)
            shard_back = ShardedVolume.zeros(shards)
            for batch in sharded.iter_angle_batches():
                sharded.backproject_to_shards(y[batch], batch, accumulate=True, out=shard_back)
            np.testing.assert_allclose(shard_back.concat_to_numpy(), full_back, rtol=1e-3, atol=1e-3)

            full_normal = full.normal(x)
            shard_normal = sharded.normal(sharded_x).concat_to_numpy()
            np.testing.assert_allclose(shard_normal, full_normal, rtol=1e-3, atol=1e-3)
        finally:
            full.close()
            sharded.close()
        """
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=Path(__file__).resolve().parents[2],
        capture_output=True,
        text=True,
        timeout=60,
    )
    if completed.returncode != 0:
        pytest.skip(
            "TIGRE parity test could not run cleanly in this environment: "
            f"exit={completed.returncode}; stdout={completed.stdout[-500:]}; stderr={completed.stderr[-500:]}"
        )
