from __future__ import annotations

import csv

import numpy as np

from src.admm_tv_mbir import ADMMIterationMetrics
from src.metrics import write_metrics_csv
from src.output_manager import OutputManager
from src.plotting import save_metrics_plots


def test_save_volume_outputs_can_skip_tif(tmp_path) -> None:
    manager = OutputManager(tmp_path)
    volume = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    npy_path, tif_path = manager.save_volume_outputs(tmp_path / "mbir", "mbir_final_volume", volume, save_tif=False)
    assert npy_path.exists()
    assert tif_path is None
    assert not (tmp_path / "mbir" / "mbir_final_volume.tif").exists()
    loaded = np.load(npy_path, allow_pickle=False)
    assert loaded.shape == volume.shape
    assert np.allclose(loaded, volume)


def test_write_metrics_csv_adds_monitoring_columns(tmp_path) -> None:
    metrics = [
        ADMMIterationMetrics(
            iteration=1,
            objective=5.0,
            data_fidelity=4.5,
            tv_term=1.0,
            primal_residual=0.1,
            dual_residual=0.05,
            relative_x_change=0.01,
            cg_residual=1e-3,
            cg_iterations=4,
            elapsed_s=2.0,
            solver="admm",
        )
    ]
    path = write_metrics_csv(tmp_path / "metrics.csv", metrics)
    assert path.exists()
    with path.open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1
    assert rows[0]["iteration"] == "1"
    assert "data_residual" in rows[0]
    assert "iteration_time_s" in rows[0]
    assert "execution_strategy" in rows[0]
    assert "h2d_total_gib" in rows[0]
    assert "device_cache_hits" in rows[0]


def test_save_metrics_plots_includes_v3_gmres_outputs(tmp_path) -> None:
    metrics = [
        ADMMIterationMetrics(
            iteration=1,
            objective=5.0,
            data_fidelity=4.5,
            tv_term=1.0,
            primal_residual=0.1,
            dual_residual=0.05,
            relative_x_change=0.01,
            cg_residual=float("nan"),
            cg_iterations=0,
            elapsed_s=2.0,
            solver="tigre_zsharded_admm_gmres",
            gmres_relative_residual=2e-3,
            gmres_iterations=7,
            gmres_restart=12,
            projection_batches=3,
            shard_count=4,
            gpu_count=1,
            residency_mode="device_tigre_hybrid",
            execution_strategy="hybrid_full_current_vector",
            operator_forward_seconds=1.2,
            operator_backproject_seconds=2.4,
            h2d_projection_gib=0.5,
            d2h_projection_gib=0.25,
            h2d_total_gib=1.5,
            d2h_total_gib=0.75,
            device_cache_hits=2,
            device_cache_misses=1,
            buffer_reuses=3,
            buffer_allocations=1,
            pool_trims=1,
        ),
        ADMMIterationMetrics(
            iteration=2,
            objective=4.0,
            data_fidelity=3.2,
            tv_term=0.8,
            primal_residual=0.06,
            dual_residual=0.03,
            relative_x_change=0.004,
            cg_residual=float("nan"),
            cg_iterations=0,
            elapsed_s=4.5,
            solver="tigre_zsharded_admm_gmres",
            gmres_relative_residual=8e-4,
            gmres_iterations=5,
            gmres_restart=12,
            projection_batches=3,
            shard_count=4,
            gpu_count=1,
            residency_mode="device_tigre_hybrid",
            execution_strategy="hybrid_full_current_vector",
            operator_forward_seconds=2.0,
            operator_backproject_seconds=3.5,
            h2d_projection_gib=0.8,
            d2h_projection_gib=0.4,
            h2d_total_gib=2.4,
            d2h_total_gib=1.2,
            device_cache_hits=5,
            device_cache_misses=1,
            buffer_reuses=7,
            buffer_allocations=1,
            pool_trims=1,
        ),
    ]
    saved = save_metrics_plots(tmp_path, metrics)
    saved_names = {path.name for path in saved}
    assert "gmres_residual_plot.png" in saved_names
    assert "gmres_iterations_plot.png" in saved_names
    assert "dual_residual_plot.png" in saved_names
    assert "v3_operator_seconds_plot.png" in saved_names
    assert "v3_device_transfer_plot.png" in saved_names
    assert "v3_device_cache_plot.png" in saved_names
    assert "v3_buffer_pool_plot.png" in saved_names
    assert all(path.exists() for path in saved)
