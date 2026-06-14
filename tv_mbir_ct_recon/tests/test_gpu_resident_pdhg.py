from __future__ import annotations

import inspect

import numpy as np
import pytest

from src.config import GPUResidentPDHGConfig
from src.gpu_pdhg_resident import GPUResidentPDHGReconstructor
from src.gpu_projector import SyntheticSumProjector
from src.gpu_runtime import create_gpu_runtime
from src.gpu_tv_kernels import add_tv_adjoint_inplace, update_tv_dual_inplace


def _cupy_or_skip():
    cp = pytest.importorskip("cupy")
    try:
        if int(cp.cuda.runtime.getDeviceCount()) <= 0:
            pytest.skip("CUDA/CuPy is unavailable.")
        cp.cuda.Device(0).use()
        cp.cuda.runtime.memGetInfo()
    except Exception as exc:
        pytest.skip(f"CUDA/CuPy is unavailable: {exc}")
    return cp


def test_gpu_tv_adjointness_small_array() -> None:
    cp = _cupy_or_skip()
    rng = cp.random.default_rng(7)
    x = rng.standard_normal((3, 4, 5), dtype=cp.float32)
    px = rng.standard_normal(x.shape, dtype=cp.float32)
    py = rng.standard_normal(x.shape, dtype=cp.float32)
    pz = rng.standard_normal(x.shape, dtype=cp.float32)
    gx = cp.zeros_like(x)
    gy = cp.zeros_like(x)
    gz = cp.zeros_like(x)
    gx[:, :, :-1] = x[:, :, 1:] - x[:, :, :-1]
    gy[:, :-1, :] = x[:, 1:, :] - x[:, :-1, :]
    gz[:-1, :, :] = x[1:, :, :] - x[:-1, :, :]

    lhs = cp.sum(gx * px + gy * py + gz * pz)
    out = cp.zeros_like(x)
    add_tv_adjoint_inplace(out, px, py, pz)
    rhs = cp.sum(x * out)

    np.testing.assert_allclose(float(lhs.get()), float(rhs.get()), rtol=2e-5, atol=2e-5)


def test_gpu_tv_dual_update_matches_direct_cupy_small_array() -> None:
    cp = _cupy_or_skip()
    rng = cp.random.default_rng(9)
    x = rng.standard_normal((3, 4, 5), dtype=cp.float32)
    px = rng.standard_normal(x.shape, dtype=cp.float32)
    py = rng.standard_normal(x.shape, dtype=cp.float32)
    pz = rng.standard_normal(x.shape, dtype=cp.float32)
    px_expected = px.copy()
    py_expected = py.copy()
    pz_expected = pz.copy()
    sigma = 0.31
    radius = 0.72

    gx = cp.zeros_like(x)
    gy = cp.zeros_like(x)
    gz = cp.zeros_like(x)
    gx[:, :, :-1] = x[:, :, 1:] - x[:, :, :-1]
    gy[:, :-1, :] = x[:, 1:, :] - x[:, :-1, :]
    gz[:-1, :, :] = x[1:, :, :] - x[:-1, :, :]
    px_expected += sigma * gx
    py_expected += sigma * gy
    pz_expected += sigma * gz
    scale = cp.maximum(1.0, cp.sqrt(px_expected**2 + py_expected**2 + pz_expected**2) / radius)
    px_expected /= scale
    py_expected /= scale
    pz_expected /= scale

    update_tv_dual_inplace(x, px, py, pz, sigma=sigma, radius=radius)

    np.testing.assert_allclose(cp.asnumpy(px), cp.asnumpy(px_expected), rtol=2e-5, atol=2e-5)
    np.testing.assert_allclose(cp.asnumpy(py), cp.asnumpy(py_expected), rtol=2e-5, atol=2e-5)
    np.testing.assert_allclose(cp.asnumpy(pz), cp.asnumpy(pz_expected), rtol=2e-5, atol=2e-5)


def test_gpu_resident_exact_batch_size_invariance_with_synthetic_projector() -> None:
    cp = _cupy_or_skip()
    runtime = create_gpu_runtime("0", min_free_vram_gb=0.0)
    projector = SyntheticSumProjector((4, 5, 6), 5, cp=cp)
    phantom = cp.zeros(projector.volume_shape, dtype=cp.float32)
    phantom[1:3, 2:4, 2:5] = 1.0
    b_dev = cp.empty(projector.projection_shape, dtype=cp.float32)
    projector.forward_batch(phantom, slice(0, projector.projection_shape[0]), b_dev)
    b = cp.asnumpy(b_dev)

    def run(batch_views: int) -> np.ndarray:
        cfg = GPUResidentPDHGConfig(
            max_iterations=3,
            lambda_tv=1e-3,
            tv_epsilon=1e-8,
            positivity=True,
            batch_views=batch_views,
            tv_dual_dtype="float32",
            power_iterations=2,
            min_free_vram_gb=0.0,
            gpus="0",
        )
        solver = GPUResidentPDHGReconstructor(projector, cfg, runtime=runtime)
        return solver.reconstruct(b).volume

    full = run(projector.projection_shape[0])
    one = run(1)

    np.testing.assert_allclose(one, full, rtol=2e-4, atol=2e-4)


def test_gpu_resident_preview_callback_copies_requested_slice_only() -> None:
    cp = _cupy_or_skip()
    runtime = create_gpu_runtime("0", min_free_vram_gb=0.0)
    projector = SyntheticSumProjector((4, 5, 6), 4, cp=cp)
    b = np.zeros(projector.projection_shape, dtype=np.float32)
    preview_payloads: list[tuple[int, object]] = []

    cfg = GPUResidentPDHGConfig(
        max_iterations=4,
        lambda_tv=1e-3,
        tv_epsilon=1e-8,
        positivity=True,
        batch_views=2,
        tv_dual_dtype="float32",
        power_iterations=1,
        metrics_every=100,
        preview_every=3,
        min_free_vram_gb=0.0,
        gpus="0",
    )

    def progress(metric, preview) -> None:
        preview_payloads.append((int(metric.iteration), preview))

    solver = GPUResidentPDHGReconstructor(
        projector,
        cfg,
        runtime=runtime,
        progress_callback=progress,
        preview_request_callback=lambda: {"view": "Sagittal", "slice_index": 2},
    )
    solver.reconstruct(b, x0=np.ones(projector.volume_shape, dtype=np.float32))

    preview_iterations = [iteration for iteration, payload in preview_payloads if payload is not None]
    assert preview_iterations == [1, 3, 4]
    for _iteration, payload in preview_payloads:
        if payload is None:
            continue
        assert payload["preview_view"] == "Sagittal"
        assert payload["preview_slice_index"] == 2
        assert payload["preview_slice_counts"] == {"Axial": 4, "Coronal": 5, "Sagittal": 6}
        assert np.asarray(payload["preview_image"]).shape == (4, 5)


def test_gpu_resident_solver_source_has_no_large_numpy_conversions_in_loop() -> None:
    source = inspect.getsource(GPUResidentPDHGReconstructor.reconstruct)
    assert "np.asarray" not in source
    assert "np.zeros" not in source
    assert "np.copy" not in source
