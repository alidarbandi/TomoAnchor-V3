from __future__ import annotations

from pathlib import Path

import numpy as np

from src.admm_tv_mbir import ADMMIterationMetrics
from src.output_manager import OutputManager
from src.pipeline import (
    _save_v3_live_checkpoint,
    _save_v3_live_metrics,
    _save_v3_live_preview,
    extract_preview_slice_for_gui,
    preview_slice_counts_for_shape,
)


def test_preview_slice_counts_for_shape_reports_orientation_lengths() -> None:
    counts = preview_slice_counts_for_shape((24, 18, 12))

    assert counts == {"Axial": 24, "Coronal": 18, "Sagittal": 12}


def test_extract_preview_slice_for_gui_returns_requested_full_resolution_slice() -> None:
    volume = np.arange(24 * 18 * 12, dtype=np.float32).reshape(24, 18, 12)

    image, view, slice_index, slice_counts = extract_preview_slice_for_gui(
        volume,
        {"view": "coronal", "slice_index": 7},
    )

    assert view == "Coronal"
    assert slice_index == 7
    assert image.shape == (24, 12)
    assert np.array_equal(image, volume[:, 7, :])
    assert slice_counts == {"Axial": 24, "Coronal": 18, "Sagittal": 12}


def test_extract_preview_slice_for_gui_clamps_slice_index() -> None:
    volume = np.arange(10 * 8 * 6, dtype=np.float32).reshape(10, 8, 6)

    image, view, slice_index, _slice_counts = extract_preview_slice_for_gui(
        volume,
        {"view": "sagittal", "slice_index": 1000},
    )

    assert view == "Sagittal"
    assert slice_index == 5
    assert np.array_equal(image, volume[:, :, 5])


def test_v3_live_disk_outputs_write_monitoring_files(tmp_path) -> None:
    output = OutputManager(tmp_path)
    folders = output.create_run()
    metric = ADMMIterationMetrics(
        iteration=2,
        objective=5.0,
        data_fidelity=4.5,
        tv_term=1.0,
        primal_residual=0.1,
        dual_residual=0.05,
        relative_x_change=0.01,
        cg_residual=float("nan"),
        cg_iterations=0,
        elapsed_s=3.0,
        solver="tigre_zsharded_admm_gmres",
        gmres_relative_residual=2e-3,
        gmres_iterations=4,
        gmres_restart=2,
        residency_mode="device_tigre_resident",
        execution_strategy="resident_full_solver",
    )
    preview_image = np.arange(12, dtype=np.float32).reshape(3, 4)
    volume = np.arange(2 * 3 * 4, dtype=np.float32).reshape(2, 3, 4)

    metric_paths = _save_v3_live_metrics(
        folders,
        [metric],
        metric,
        solver="tigre_zsharded_admm_gmres",
        max_iterations=10,
    )
    preview_paths = _save_v3_live_preview(
        folders,
        metric,
        {
            "preview_image": preview_image,
            "preview_view": "Axial",
            "preview_slice_index": 1,
            "preview_slice_counts": {"Axial": 2, "Coronal": 3, "Sagittal": 4},
        },
        solver="tigre_zsharded_admm_gmres",
        max_iterations=10,
    )
    checkpoint_paths = _save_v3_live_checkpoint(
        output,
        folders,
        volume,
        None,
        metric,
        solver="tigre_zsharded_admm_gmres",
        max_iterations=10,
    )

    assert (folders.metrics / "metrics.csv").exists()
    assert (folders.metrics / "live_status.json").exists()
    assert (folders.mbir / "live_status.json").exists()
    assert (folders.mbir / "checkpoint_status.json").exists()
    assert (folders.mbir / "mbir_live_preview.png").exists()
    assert (folders.mbir / "mbir_live_preview.npy").exists()
    assert (folders.mbir / "mbir_checkpoint_latest.npy").exists()
    assert (folders.mbir / "mbir_final_volume.npy").exists()
    assert all(Path(path).exists() for path in {**metric_paths, **preview_paths, **checkpoint_paths}.values())
