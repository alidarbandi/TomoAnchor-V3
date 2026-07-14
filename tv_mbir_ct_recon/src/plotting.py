from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .admm_tv_mbir import ADMMIterationMetrics
from .io_utils import replace_file_atomically, save_png_image, temporary_output_path


def save_volume_preview(path: str | Path, volume: np.ndarray, title: str = "Volume preview") -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    vol = np.asarray(volume, dtype=np.float32)
    z = vol.shape[0] // 2
    y = vol.shape[1] // 2
    x = vol.shape[2] // 2
    fig, axes = plt.subplots(1, 3, figsize=(11, 4), constrained_layout=True)
    slices = [(vol[z], "Axial"), (vol[:, y, :], "Coronal"), (vol[:, :, x], "Sagittal")]
    for axis, (image, label) in zip(axes, slices):
        finite = image[np.isfinite(image)]
        if finite.size:
            low, high = np.percentile(finite, [1, 99])
        else:
            low, high = 0.0, 1.0
        if high <= low:
            high = low + 1.0
        axis.imshow(image, cmap="gray", vmin=low, vmax=high)
        axis.set_title(label)
        axis.axis("off")
    fig.suptitle(title)
    temp = temporary_output_path(output, suffix=".png.tmp")
    fig.savefig(temp, dpi=150)
    plt.close(fig)
    return replace_file_atomically(temp, output)


def save_metrics_plots(folder: str | Path, metrics: list[ADMMIterationMetrics]) -> list[Path]:
    output = Path(folder)
    output.mkdir(parents=True, exist_ok=True)
    if not metrics:
        return []
    iterations = [m.iteration for m in metrics]
    data_residual = [float(np.sqrt(max(2.0 * m.data_fidelity, 0.0))) for m in metrics]
    saved: list[Path] = []
    saved.append(_plot_series(output / "objective_plot.png", iterations, [m.objective for m in metrics], "Objective"))
    saved.append(_plot_series(output / "data_residual_plot.png", iterations, data_residual, "Full-data residual ||Ax-b||", logy=True))
    saved.append(
        _plot_multi(
            output / "data_tv_terms_plot.png",
            iterations,
            {"Data term": [m.data_fidelity for m in metrics], "TV term": [m.tv_term for m in metrics]},
            "Data and TV terms",
        )
    )
    saved.append(_plot_series(output / "relative_change_plot.png", iterations, [m.relative_x_change for m in metrics], "Relative x-change", logy=True))
    primal_residuals = _metric_series(metrics, "primal_residual")
    dual_residuals = _metric_series(metrics, "dual_residual")
    cg_residuals = _metric_series(metrics, "cg_residual")
    gmres_residuals = _metric_series(metrics, "gmres_relative_residual")
    gmres_iterations = _metric_series(metrics, "gmres_iterations")
    operator_forward_seconds = _metric_series(metrics, "operator_forward_seconds")
    operator_backproject_seconds = _metric_series(metrics, "operator_backproject_seconds")
    h2d_total_gib = _metric_series(metrics, "h2d_total_gib")
    d2h_total_gib = _metric_series(metrics, "d2h_total_gib")
    h2d_projection_gib = _metric_series(metrics, "h2d_projection_gib")
    d2h_projection_gib = _metric_series(metrics, "d2h_projection_gib")
    device_cache_hits = _metric_series(metrics, "device_cache_hits")
    device_cache_misses = _metric_series(metrics, "device_cache_misses")
    buffer_reuses = _metric_series(metrics, "buffer_reuses")
    buffer_allocations = _metric_series(metrics, "buffer_allocations")
    pool_trims = _metric_series(metrics, "pool_trims")
    if _has_finite_values(primal_residuals):
        saved.append(_plot_series(output / "residuals_plot.png", iterations, primal_residuals, "ADMM primal residual", logy=True))
    if _has_finite_values(dual_residuals):
        saved.append(_plot_series(output / "dual_residual_plot.png", iterations, dual_residuals, "ADMM dual residual", logy=True))
    if _has_finite_values(cg_residuals):
        saved.append(_plot_series(output / "cg_residual_plot.png", iterations, cg_residuals, "CG residual", logy=True))
    if _has_finite_values(gmres_residuals):
        saved.append(_plot_series(output / "gmres_residual_plot.png", iterations, gmres_residuals, "GMRES residual", logy=True))
        saved.append(_plot_series(output / "gmres_iterations_plot.png", iterations, gmres_iterations, "GMRES iterations"))
    if _has_positive_values(operator_forward_seconds) or _has_positive_values(operator_backproject_seconds):
        saved.append(
            _plot_multi(
                output / "v3_operator_seconds_plot.png",
                iterations,
                {"Forward": operator_forward_seconds, "Backproject": operator_backproject_seconds},
                "V3 TIGRE operator seconds",
            )
        )
    if _has_positive_values(h2d_total_gib) or _has_positive_values(d2h_total_gib):
        saved.append(
            _plot_multi(
                output / "v3_device_transfer_plot.png",
                iterations,
                {
                    "H2D total": h2d_total_gib,
                    "D2H total": d2h_total_gib,
                    "H2D projections": h2d_projection_gib,
                    "D2H projections": d2h_projection_gib,
                },
                "V3 device transfer GiB",
            )
        )
    if _has_positive_values(device_cache_hits) or _has_positive_values(device_cache_misses):
        saved.append(
            _plot_multi(
                output / "v3_device_cache_plot.png",
                iterations,
                {"Hits": device_cache_hits, "Misses": device_cache_misses},
                "V3 device shard cache",
            )
        )
    if _has_positive_values(buffer_reuses) or _has_positive_values(buffer_allocations) or _has_positive_values(pool_trims):
        saved.append(
            _plot_multi(
                output / "v3_buffer_pool_plot.png",
                iterations,
                {"Reuses": buffer_reuses, "Allocations": buffer_allocations, "Pool trims": pool_trims},
                "V3 device buffer pool",
            )
        )
    return saved


def _metric_series(metrics: list[ADMMIterationMetrics], name: str) -> list[float]:
    values: list[float] = []
    for metric in metrics:
        try:
            values.append(float(getattr(metric, name)))
        except Exception:
            values.append(float("nan"))
    return values


def _has_finite_values(values: list[float]) -> bool:
    return bool(np.any(np.isfinite(np.asarray(values, dtype=np.float64))))


def _has_positive_values(values: list[float]) -> bool:
    return bool(np.any(np.asarray(values, dtype=np.float64) > 0.0))


def _plot_series(path: Path, x: list[int], y: list[float], title: str, logy: bool = False) -> Path:
    fig, ax = plt.subplots(figsize=(6, 4), constrained_layout=True)
    ax.plot(x, y, marker="o", linewidth=1.4)
    ax.set_xlabel("Iteration")
    ax.set_ylabel(title)
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    if logy:
        ax.set_yscale("log")
    temp = temporary_output_path(path, suffix=".png.tmp")
    fig.savefig(temp, dpi=150)
    plt.close(fig)
    return replace_file_atomically(temp, path)


def _plot_multi(path: Path, x: list[int], series: dict[str, list[float]], title: str) -> Path:
    fig, ax = plt.subplots(figsize=(6, 4), constrained_layout=True)
    for label, y in series.items():
        ax.plot(x, y, marker="o", linewidth=1.4, label=label)
    ax.set_xlabel("Iteration")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend()
    temp = temporary_output_path(path, suffix=".png.tmp")
    fig.savefig(temp, dpi=150)
    plt.close(fig)
    return replace_file_atomically(temp, path)
