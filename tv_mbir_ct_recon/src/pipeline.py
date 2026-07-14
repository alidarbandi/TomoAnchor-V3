from __future__ import annotations

import gc
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from .admm_tv_mbir import ADMMResult, ADMMTVMBIRReconstructor
from .cancel_utils import raise_if_cancelled
from .config import AppConfig
from .distributed_tigre import estimate_distributed_full_data_overhead_gb
from .geometry_tigre import angles_for_tigre, geometry_report, params_from_config
from .gpu_utils import resolve_gpu_selection
from .gpu_pdhg_memory import plan_gpu_pdhg_memory
from .io_utils import read_tiff_float32, replace_file_atomically, save_image, save_png_image, temporary_output_path
from .logging_utils import MemoryLog, write_text_lines
from .metadata_zeiss import (
    ANGLE_HINTS,
    ANGLE_RAD_HINTS,
    FILENAME_HINTS,
    X_SHIFT_HINTS,
    Y_SHIFT_HINTS,
    find_metadata_csv,
    load_metadata_csv,
    suggest_column,
    suggest_optional_column,
    validate_metadata,
)
from .metrics import write_metrics_csv
from .memory_utils import (
    SYSTEM_RAM_SAFETY_FRACTION,
    estimate_mbir_memory,
    estimate_low_memory_pdhg_cpu_gb,
    minimum_available_system_memory_gb,
    query_all_nvidia_gpu_memory,
    query_system_memory,
    recommended_projection_batch_size,
    estimate_streaming_subset_tv_cpu_gb,
)
from .mbir_debug import (
    alignment_for_mbir_debug,
    geometry_for_mbir_debug,
    mbir_debug_is_active,
    preprocessing_for_mbir_debug,
    validation_for_mbir_debug,
)
from .output_manager import OutputManager, RunFolders
from .pdhg_tv_mbir import PDHGTVMBIRReconstructor
from .plotting import save_metrics_plots, save_volume_preview
from .preprocessing import prepare_tigre_projection_input, run_preprocessing
from .subset_tv_mbir import StreamingSubsetTVReconstructor
from .tigre_ops import TigreConeBeamOperator, fdk_initialization, gpu_diagnostics, run_fdk_reconstruction
from .tigre_device_backend import device_tigre_backend_info
from .zshard_geometry import partition_volume_z
from .zsharded_memory import plan_zsharded_admm_memory


@dataclass
class PipelineResult:
    run_folders: RunFolders
    attenuation_shape: tuple[int, int, int]
    fdk_volume: np.ndarray | None
    mbir_result: ADMMResult | None
    report_lines: list[str]


def preview_slice_counts_for_shape(volume_shape: tuple[int, int, int]) -> dict[str, int]:
    if len(volume_shape) != 3:
        raise ValueError(f"Expected a 3-D volume shape, got {volume_shape}")
    return {
        "Axial": max(1, int(volume_shape[0])),
        "Coronal": max(1, int(volume_shape[1])),
        "Sagittal": max(1, int(volume_shape[2])),
    }


def extract_preview_slice_for_gui(
    volume: np.ndarray,
    request: object | None = None,
) -> tuple[np.ndarray, str, int, dict[str, int]]:
    vol = np.asarray(volume, dtype=np.float32)
    if vol.ndim != 3:
        raise ValueError(f"Expected a 3-D MBIR preview volume, got shape {vol.shape}")
    slice_counts = preview_slice_counts_for_shape(tuple(int(v) for v in vol.shape))
    request_map = request if isinstance(request, dict) else {}
    view_text = str(request_map.get("view") or "Axial").strip().lower()
    if view_text.startswith("cor"):
        view = "Coronal"
    elif view_text.startswith("sag"):
        view = "Sagittal"
    else:
        view = "Axial"
    default_index = max(0, slice_counts[view] // 2)
    slice_index = int(request_map.get("slice_index", default_index))
    slice_index = min(max(slice_index, 0), slice_counts[view] - 1)
    if view == "Coronal":
        image = vol[:, slice_index, :]
    elif view == "Sagittal":
        image = vol[:, :, slice_index]
    else:
        image = vol[slice_index]
    return np.ascontiguousarray(image, dtype=np.float32), view, slice_index, slice_counts


def _save_numpy_atomic(path: str | Path, array: np.ndarray) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = temporary_output_path(output, suffix=".npy.tmp")
    with temp.open("wb") as handle:
        np.save(handle, np.asarray(array, dtype=np.float32), allow_pickle=False)
    return replace_file_atomically(temp, output)


def _write_json_atomic(path: str | Path, payload: dict[str, object]) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = temporary_output_path(output, suffix=".json.tmp")
    temp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return replace_file_atomically(temp, output)


def _metric_status_payload(
    metric: object,
    *,
    event: str,
    solver: str,
    max_iterations: int,
    paths: dict[str, str] | None = None,
) -> dict[str, object]:
    return {
        "event": str(event),
        "solver": str(solver),
        "iteration": int(getattr(metric, "iteration", 0) or 0),
        "max_iterations": int(max_iterations),
        "objective": float(getattr(metric, "objective", float("nan"))),
        "data_fidelity": float(getattr(metric, "data_fidelity", float("nan"))),
        "relative_x_change": float(getattr(metric, "relative_x_change", float("nan"))),
        "gmres_relative_residual": float(getattr(metric, "gmres_relative_residual", float("nan"))),
        "gmres_iterations": int(getattr(metric, "gmres_iterations", 0) or 0),
        "residency_mode": str(getattr(metric, "residency_mode", "") or ""),
        "execution_strategy": str(getattr(metric, "execution_strategy", "") or ""),
        "elapsed_s": float(getattr(metric, "elapsed_s", 0.0) or 0.0),
        "paths": dict(paths or {}),
    }


def _save_v3_live_metrics(
    folders: RunFolders,
    metrics: list[object],
    latest_metric: object,
    *,
    solver: str,
    max_iterations: int,
) -> dict[str, str]:
    paths = {"metrics_csv": str(write_metrics_csv(folders.metrics / "metrics.csv", metrics))}
    save_metrics_plots(folders.metrics, metrics)
    _write_json_atomic(
        folders.metrics / "live_status.json",
        _metric_status_payload(
            latest_metric,
            event="metrics",
            solver=solver,
            max_iterations=max_iterations,
            paths=paths,
        ),
    )
    return paths


def _save_v3_live_preview(
    folders: RunFolders,
    metric: object,
    preview_payload: dict[str, object],
    *,
    solver: str,
    max_iterations: int,
) -> dict[str, str]:
    image = np.ascontiguousarray(preview_payload.get("preview_image"), dtype=np.float32)
    view = str(preview_payload.get("preview_view") or "Axial")
    slice_index = int(preview_payload.get("preview_slice_index") or 0)
    iteration = int(getattr(metric, "iteration", 0) or 0)
    safe_view = view.lower().replace(" ", "_")
    preview_folder = folders.snapshots / "previews"
    stem = f"v3_preview_iter_{iteration:06d}_{safe_view}_{slice_index:04d}"
    paths = {
        "preview_latest_tif": str(save_image(folders.mbir / "mbir_live_preview.tif", image)),
        "preview_latest_png": str(save_png_image(folders.mbir / "mbir_live_preview.png", image)),
        "preview_latest_npy": str(_save_numpy_atomic(folders.mbir / "mbir_live_preview.npy", image)),
        "preview_iteration_tif": str(save_image(preview_folder / f"{stem}.tif", image)),
        "preview_iteration_png": str(save_png_image(preview_folder / f"{stem}.png", image)),
        "preview_iteration_npy": str(_save_numpy_atomic(preview_folder / f"{stem}.npy", image)),
    }
    payload = _metric_status_payload(
        metric,
        event="preview",
        solver=solver,
        max_iterations=max_iterations,
        paths=paths,
    )
    payload["preview"] = {
        "view": view,
        "slice_index": slice_index,
        "slice_counts": preview_payload.get("preview_slice_counts", {}),
    }
    _write_json_atomic(folders.mbir / "live_status.json", payload)
    return paths


def _save_v3_live_checkpoint(
    output: OutputManager,
    folders: RunFolders,
    volume: np.ndarray,
    fdk_volume: np.ndarray | None,
    metric: object,
    *,
    solver: str,
    max_iterations: int,
) -> dict[str, str]:
    checkpoint = np.ascontiguousarray(volume, dtype=np.float32)
    final_npy, _ = output.save_volume_outputs(folders.mbir, "mbir_final_volume", checkpoint, save_tif=False)
    checkpoint_npy, _ = output.save_volume_outputs(folders.mbir, "mbir_checkpoint_latest", checkpoint, save_tif=False)
    paths = {
        "rolling_final_volume_npy": str(final_npy),
        "checkpoint_latest_npy": str(checkpoint_npy),
        "checkpoint_preview_png": str(
            save_volume_preview(
                folders.mbir / "mbir_checkpoint_latest_preview.png",
                checkpoint,
                f"V3 ADMM-GMRES checkpoint iteration {int(getattr(metric, 'iteration', 0) or 0)}",
            )
        ),
    }
    if fdk_volume is not None:
        paths["checkpoint_minus_fdk_preview_png"] = str(
            save_volume_preview(
                folders.mbir / "mbir_checkpoint_minus_fdk_preview.png",
                checkpoint - fdk_volume,
                "V3 ADMM-GMRES checkpoint minus FDK",
            )
        )
    _write_json_atomic(
        folders.mbir / "checkpoint_status.json",
        _metric_status_payload(
            metric,
            event="checkpoint",
            solver=solver,
            max_iterations=max_iterations,
            paths=paths,
        ),
    )
    return paths


def execute_pipeline(
    config: AppConfig,
    run_fdk: bool = False,
    run_mbir: bool = False,
    preprocess_only: bool = False,
    logger: Callable[[str], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
    mbir_progress_callback: Callable[[object], None] | None = None,
    mbir_preview_request_callback: Callable[[], object] | None = None,
) -> PipelineResult:
    output = OutputManager(config.input.output_folder or "output")
    folders = output.create_run()
    output.save_config(folders, config)
    log = MemoryLog(
        callback=logger,
        verbose=logger is None and config.logging.verbose,
        persist_path=folders.root / "log.txt",
    )
    log.write(f"Created run folder: {folders.root}")
    raise_if_cancelled(cancel_check, "Pipeline cancelled.")

    metadata_csv = find_metadata_csv(config.input.metadata_path)
    frame = load_metadata_csv(metadata_csv)
    columns = [str(column) for column in frame.columns]
    filename_column = config.metadata.filename_column or suggest_column(columns, FILENAME_HINTS)
    angle_column = config.metadata.angle_column or suggest_column(columns, ANGLE_HINTS)
    angle_rad_column = config.metadata.angle_rad_column or suggest_optional_column(columns, ANGLE_RAD_HINTS)
    x_shift_column = config.metadata.x_shift_column or suggest_optional_column(columns, X_SHIFT_HINTS)
    y_shift_column = config.metadata.y_shift_column or suggest_optional_column(columns, Y_SHIFT_HINTS)
    validation = validate_metadata(
        frame,
        config.input.projection_folder,
        filename_column,
        angle_column,
        angle_rad_column,
        x_shift_column,
        y_shift_column,
        remove_duplicate_endpoint=config.metadata.remove_duplicate_endpoint,
        reverse_angle_order=config.metadata.reverse_angle_order,
    )
    if validation.duplicate_filenames:
        raise ValueError(f"Duplicate projection filenames in metadata: {validation.duplicate_filenames[:10]}")
    if validation.missing_files:
        raise FileNotFoundError(f"Missing projection files: {validation.missing_files[:10]}")
    log.write(f"Validated {len(validation.records)} projection records from {metadata_csv}")

    mbir_debug_active = bool(
        run_mbir and mbir_debug_is_active(config.mbir.debug_pixel_binning, config.mbir.projection_stride)
    )
    run_validation = validation
    run_preprocessing_config = config.preprocessing
    run_alignment_config = config.alignment
    if mbir_debug_active:
        run_validation = validation_for_mbir_debug(
            validation,
            config.mbir.debug_pixel_binning,
            config.mbir.projection_stride,
        )
        run_preprocessing_config = preprocessing_for_mbir_debug(
            config.preprocessing,
            config.mbir.debug_pixel_binning,
        )
        log.write(
            "MBIR debug sampling active: "
            f"using {len(run_validation.records)} / {len(validation.records)} projections, "
            f"extra pixel binning {tuple(config.mbir.debug_pixel_binning)}."
        )
        if run_preprocessing_config.binning != config.preprocessing.binning:
            log.write(
                "MBIR effective preprocessing binning/crop: "
                f"binning {tuple(config.preprocessing.binning)} -> {tuple(run_preprocessing_config.binning)}, "
                f"crop {tuple(config.preprocessing.crop)} -> {tuple(run_preprocessing_config.crop)}"
            )

    preprocessing = run_preprocessing(
        run_validation,
        config.input.projection_folder,
        config.input.flat_folder,
        config.input.dark_folder,
        run_preprocessing_config,
        run_alignment_config,
        progress=log.write,
        cancel_check=cancel_check,
    )
    write_text_lines(folders.preprocessing / "preprocessed_projection_stack_info.txt", preprocessing.report_lines)
    if preprocessing.attenuation_stack.size:
        preview_index = min(preprocessing.attenuation_stack.shape[0] // 2, preprocessing.attenuation_stack.shape[0] - 1)
        save_image(folders.preprocessing / "preprocessed_projection_preview.tif", preprocessing.attenuation_stack[preview_index])
    log.extend(preprocessing.report_lines)

    tigre_input, transpose_report = prepare_tigre_projection_input(
        preprocessing.attenuation_stack,
        config.preprocessing.transpose_for_tigre,
    )
    raise_if_cancelled(cancel_check, "Pipeline cancelled after preprocessing.")
    preprocessing.raw_stack = np.empty((0, 0, 0), dtype=np.float32)
    preprocessing.transmission_stack = None
    preprocessing.attenuation_stack = np.empty((0, 0, 0), dtype=np.float32)
    gc.collect()
    detector_shape = tigre_input.shape[1:]
    run_geometry_config = config.geometry
    if mbir_debug_active:
        run_geometry_config = geometry_for_mbir_debug(
            config.geometry,
            config.mbir.debug_pixel_binning,
            detector_shape,
            transpose_for_tigre=config.preprocessing.transpose_for_tigre,
        )
        run_alignment_config = alignment_for_mbir_debug(
            config.alignment,
            config.mbir.debug_pixel_binning,
            transpose_for_tigre=config.preprocessing.transpose_for_tigre,
        )
    params = params_from_config(run_geometry_config, detector_shape=detector_shape, alignment=run_alignment_config)
    angles = angles_for_tigre(run_validation.angles_rad, run_geometry_config.invert_angle_sign_for_tigre)
    geom_lines = geometry_report(params, angles, tigre_input, angle_sign=-1 if config.geometry.invert_angle_sign_for_tigre else 1)
    detected_gpu_infos = query_all_nvidia_gpu_memory() if config.gpu.use_gpu else []
    gpu_selection = resolve_gpu_selection(
        config.gpu.use_gpu,
        config.gpu.gpu_selector,
        config.gpu.gpu_id,
        [info.gpu_id for info in detected_gpu_infos],
    )
    selected_gpu_ids = gpu_selection.gpu_ids
    selected_gpu_infos = [info for info in detected_gpu_infos if info.gpu_id in selected_gpu_ids]
    selected_gpu_count = max(1, len(selected_gpu_ids)) if config.gpu.use_gpu else 1
    selected_gpu_min_free_gb = min((info.free_gb for info in selected_gpu_infos), default=None)
    selected_gpu_min_total_gb = min((info.total_gb for info in selected_gpu_infos), default=None)
    selected_gpu_total_free_gb = sum(info.free_gb for info in selected_gpu_infos)
    selected_gpu_total_total_gb = sum(info.total_gb for info in selected_gpu_infos)
    requested_memory_mode = str(config.mbir.memory_mode or "auto").strip().lower()
    streaming_mode = requested_memory_mode in {"auto", "projection_streaming", "ordered_subsets"}
    system_memory = query_system_memory()
    effective_projection_batch_size = max(1, int(config.mbir.projection_batch_size))
    batch_adjustment_lines: list[str] = []
    if run_mbir and streaming_mode and len(angles) > 64 and effective_projection_batch_size >= len(angles):
        batch_adjustment_lines.extend(
            [
                "Projection batch size was capped so projection streaming does not silently become a full-stack TIGRE call.",
                f"Requested projection batch size: {effective_projection_batch_size}",
                "Effective projection batch size before GPU-memory tuning: 64",
            ]
        )
        effective_projection_batch_size = 64
    if run_mbir and streaming_mode and selected_gpu_min_total_gb is not None:
        one_view_estimate = estimate_mbir_memory(
            len(angles),
            detector_shape,
            tuple(params.volume_voxels),
            projection_batch_size=1,
            gpu_count=selected_gpu_count,
        )
        if one_view_estimate.gpu_operator_estimate_gb > 0.98 * selected_gpu_min_total_gb:
            raise RuntimeError(
                "The requested full-resolution MBIR volume is estimated to exceed this GPU's total memory even with "
                "one projection per TIGRE batch. Projection streaming cannot fix this because each TIGRE call still "
                "needs the full reconstruction volume on the GPU. Use a GPU with more "
                "memory, reduce the reconstruction volume grid for a debug run, or choose a smaller physical ROI."
            )
        if selected_gpu_min_free_gb is not None and one_view_estimate.gpu_operator_estimate_gb > 0.90 * selected_gpu_min_free_gb:
            batch_adjustment_lines.extend(
                [
                    "Warning: even one projection per TIGRE batch is close to the currently free GPU memory.",
                    "Close other GPU applications or reduce the reconstruction volume if TIGRE reports cudaMalloc failures.",
                ]
            )
        recommended_batch = recommended_projection_batch_size(
            len(angles),
            detector_shape,
            tuple(params.volume_voxels),
            selected_gpu_min_free_gb if selected_gpu_min_free_gb is not None else 0.0,
            gpu_count=selected_gpu_count,
        )
        if recommended_batch < effective_projection_batch_size:
            batch_adjustment_lines.extend(
                [
                    "Projection batch size was reduced automatically to avoid a TIGRE/CUDA allocation failure.",
                    f"Requested projection batch size: {effective_projection_batch_size}",
                    f"Effective projection batch size: {recommended_batch}",
                ]
            )
            effective_projection_batch_size = recommended_batch
        elif effective_projection_batch_size == 1 and recommended_batch > 1:
            batch_adjustment_lines.extend(
                [
                    "Projection batch size is 1. This is memory-safe, but it can underutilize the GPU because each "
                    "TIGRE call contains very little projection work.",
                    f"Current GPU-memory estimate suggests up to about {recommended_batch} views per batch may fit.",
                ]
            )
    memory_estimate = estimate_mbir_memory(
        len(angles),
        detector_shape,
        tuple(params.volume_voxels),
        projection_batch_size=effective_projection_batch_size if streaming_mode else None,
        gpu_count=selected_gpu_count,
    )
    requested_solver = _normalize_solver(config.mbir.solver)
    low_memory_cpu_gb = estimate_low_memory_pdhg_cpu_gb(
        memory_estimate.projection_gb,
        memory_estimate.volume_gb,
        dual_dtype=config.mbir.pdhg_dual_dtype,
    )
    subset_tv_cpu_gb = estimate_streaming_subset_tv_cpu_gb(memory_estimate.projection_gb, memory_estimate.volume_gb)
    distributed_overhead = estimate_distributed_full_data_overhead_gb(
        memory_estimate.projection_gb,
        memory_estimate.volume_gb,
        selected_gpu_count,
    )
    effective_solver = requested_solver
    if effective_solver == "auto":
        effective_solver = "admm"
        if system_memory is not None and memory_estimate.cpu_working_set_gb > SYSTEM_RAM_SAFETY_FRACTION * system_memory.total_gb:
            effective_solver = "pdhg_low_memory"
        elif system_memory is not None and system_memory.available_gb < minimum_available_system_memory_gb(memory_estimate):
            effective_solver = "pdhg_low_memory"
        if (
            system_memory is not None
            and effective_solver == "pdhg_low_memory"
            and low_memory_cpu_gb > 0.65 * system_memory.total_gb
        ):
            effective_solver = "streaming_subset_tv"
    minimum_available_ram_gb = minimum_available_system_memory_gb(memory_estimate)
    if run_mbir and system_memory is not None:
        if effective_solver == "admm" and memory_estimate.cpu_working_set_gb > SYSTEM_RAM_SAFETY_FRACTION * system_memory.total_gb:
            raise RuntimeError(
                "The requested ADMM/CG MBIR run is estimated to exceed safe physical system RAM. "
                f"Estimated MBIR CPU working arrays: {memory_estimate.cpu_working_set_gb:.2f} GB; "
                f"system RAM total: {system_memory.total_gb:.2f} GB. "
                "Use solver=auto or solver=pdhg_low_memory to avoid the ADMM/CG volume pile-up, or reduce the "
                "reconstruction volume."
            )
        if effective_solver == "admm" and system_memory.available_gb < minimum_available_ram_gb:
            raise RuntimeError(
                "Available system RAM is too low to call TIGRE Atb safely. "
                f"Available RAM: {system_memory.available_gb:.2f} GB; "
                f"minimum transient headroom estimate: {minimum_available_ram_gb:.2f} GB. "
                "Close other applications or reduce the reconstruction volume before running MBIR. "
                "Low physical RAM can make TIGRE/CUDA report cudaMalloc out-of-memory even when Task Manager does "
                "not show VRAM as full."
            )
        if effective_solver == "pdhg_low_memory" and low_memory_cpu_gb > SYSTEM_RAM_SAFETY_FRACTION * system_memory.total_gb:
            raise RuntimeError(
                "Even the low-memory PDHG solver is estimated to exceed safe physical system RAM. "
                f"Estimated low-memory PDHG CPU working arrays: {low_memory_cpu_gb:.2f} GB; "
                f"system RAM total: {system_memory.total_gb:.2f} GB. "
                "Use fewer voxels, crop the ROI, or choose float16 PDHG TV dual arrays."
            )
        if effective_solver == "streaming_subset_tv" and subset_tv_cpu_gb > SYSTEM_RAM_SAFETY_FRACTION * system_memory.total_gb:
            raise RuntimeError(
                "Even streaming subset-TV is estimated to exceed safe physical system RAM. "
                f"Estimated streaming subset-TV CPU working arrays: {subset_tv_cpu_gb:.2f} GB; "
                f"system RAM total: {system_memory.total_gb:.2f} GB. "
                "Use fewer voxels, crop the ROI, or close memory-heavy applications."
            )
    fdk_init_estimate = estimate_mbir_memory(
        len(angles),
        detector_shape,
        tuple(params.volume_voxels),
        gpu_count=selected_gpu_count,
    )
    operator_memory_mode = config.mbir.memory_mode
    if effective_solver in {"pdhg_low_memory", "streaming_subset_tv"} and config.mbir.memory_mode == "ordered_subsets":
        operator_memory_mode = "projection_streaming"
    distributed_mode_notes: list[str] = []
    if requested_memory_mode == "distributed_full_data":
        distributed_mode_notes.extend(
            [
                f"Estimated distributed full-data shared CPU buffers: {distributed_overhead.shared_buffers_gb:.2f} GB",
                f"Estimated distributed full-data transient CPU peak: {distributed_overhead.transient_peak_gb:.2f} GB",
            ]
        )
        if not config.gpu.use_gpu or len(selected_gpu_ids) <= 1:
            operator_memory_mode = "full_gpu"
            distributed_mode_notes.append(
                "Distributed full-data mode requested, but fewer than two GPUs are selected. Falling back to full_gpu."
            )
        elif effective_solver == "streaming_subset_tv":
            operator_memory_mode = "projection_streaming"
            distributed_mode_notes.append(
                "streaming_subset_tv uses projection_streaming internally; distributed_full_data is reserved for exact full-data Ax/A^T calls."
            )
        elif system_memory is not None:
            solver_cpu_gb = (
                memory_estimate.cpu_working_set_gb
                if effective_solver == "admm"
                else low_memory_cpu_gb
                if effective_solver == "pdhg_low_memory"
                else subset_tv_cpu_gb
            )
            if solver_cpu_gb + distributed_overhead.shared_buffers_gb > SYSTEM_RAM_SAFETY_FRACTION * system_memory.total_gb:
                operator_memory_mode = "full_gpu"
                distributed_mode_notes.append(
                    "Distributed full-data mode was downgraded to full_gpu because the extra shared "
                    "CPU buffers would exceed the safe physical RAM budget."
                )
            elif system_memory.available_gb < minimum_available_ram_gb + distributed_overhead.shared_buffers_gb:
                operator_memory_mode = "full_gpu"
                distributed_mode_notes.append(
                    "Distributed full-data mode was downgraded to full_gpu because currently available "
                    "system RAM is too low for the additional shared CPU buffers."
                )
    memory_lines = memory_estimate.report_lines()
    if mbir_debug_active:
        memory_lines.extend(
            [
                "",
                "MBIR debug sampling",
                "-------------------",
                f"Extra MBIR pixel binning y/x: {tuple(config.mbir.debug_pixel_binning)[0]} x {tuple(config.mbir.debug_pixel_binning)[1]}",
                f"MBIR projection stride: every {int(config.mbir.projection_stride)} projection(s)",
                f"Projection views used for MBIR: {len(run_validation.records)} / {len(validation.records)}",
                f"Effective preprocessing binning y/x: {tuple(run_preprocessing_config.binning)[0]} x {tuple(run_preprocessing_config.binning)[1]}",
                f"Effective preprocessing crop top/bottom/left/right: {tuple(run_preprocessing_config.crop)}",
                f"MBIR detector rows/cols: {detector_shape[0]} x {detector_shape[1]}",
                f"MBIR volume voxels z/y/x: {params.volume_voxels[0]} x {params.volume_voxels[1]} x {params.volume_voxels[2]}",
                "FDK initialization for this MBIR run uses the same sampled projection stack and geometry.",
                "Existing FDK initialization volumes are resized to this MBIR volume grid when needed.",
            ]
        )
    memory_lines.extend(
        [
            "",
            "MBIR memory strategy",
            "--------------------",
            f"Memory mode: {config.mbir.memory_mode}",
            f"Effective operator memory mode: {operator_memory_mode}",
            f"Requested projection batch size: {config.mbir.projection_batch_size}",
            f"Effective projection batch size: {effective_projection_batch_size if streaming_mode else 'not used'}",
            f"Ordered subset count: {config.mbir.ordered_subset_count}",
            f"Requested MBIR solver: {config.mbir.solver}",
            f"Effective MBIR solver: {effective_solver}",
            f"Resolved GPU selection: {gpu_selection.describe()} (selector='{gpu_selection.selector}')",
            f"Estimated low-memory PDHG CPU working arrays: {low_memory_cpu_gb:.2f} GB",
            f"Estimated streaming subset-TV CPU working arrays: {subset_tv_cpu_gb:.2f} GB",
            f"Estimated per-GPU TIGRE working set: {memory_estimate.gpu_operator_estimate_gb:.2f} GB",
            f"Estimated monolithic FDK initialization per-GPU working set: {fdk_init_estimate.gpu_operator_estimate_gb:.2f} GB",
            "Backprojection type: TIGRE matched adjoint for MBIR",
            "Default projection streaming evaluates the full data term in batches and preserves full-data MBIR quality.",
        ]
    )
    if requested_solver == "auto" and effective_solver == "pdhg_low_memory":
        memory_lines.extend(
            [
                "Auto solver selected low-memory PDHG because ADMM/CG would exceed the available RAM budget.",
                "PDHG uses projection batching plus first-order primal-dual TV updates instead of CG inner solves.",
            ]
        )
    if requested_solver == "auto" and effective_solver == "streaming_subset_tv":
        memory_lines.extend(
            [
                "Auto solver selected streaming subset-TV because ADMM/CG and PDHG would use too much RAM.",
                "Streaming subset-TV updates after each projection batch and discards the batch gradient immediately.",
            ]
        )
    if effective_solver in {"pdhg_low_memory", "streaming_subset_tv"} and config.mbir.memory_mode == "ordered_subsets":
        memory_lines.append(f"{effective_solver} uses projection_streaming internally for stable batch scheduling.")
    memory_lines.extend(distributed_mode_notes)
    memory_lines.extend(batch_adjustment_lines)
    if effective_solver == "pdhg_gpu_resident":
        resident_plan = plan_gpu_pdhg_memory(
            tuple(params.volume_voxels),
            tuple(tigre_input.shape),
            config.gpu_pdhg,
            gpu_count=selected_gpu_count,
            min_free_vram_gb=selected_gpu_min_free_gb,
        )
        memory_lines.extend(["", *resident_plan.report_lines()])
    v3_memory_plan = None
    if effective_solver == "tigre_zsharded_admm_gmres":
        v3_memory_plan = plan_zsharded_admm_memory(
            tuple(params.volume_voxels),
            detector_shape,
            len(angles),
            projection_batch_size=int(config.zsharded_admm.projection_batch_size),
            shard_count=config.zsharded_admm.shard_count,
            gpu_count=selected_gpu_count,
            gpu_ids=selected_gpu_ids,
            residency_mode=str(config.zsharded_admm.residency_mode),
            gmres_restart=int(config.zsharded_admm.gmres_restart),
            config=config.zsharded_admm,
            system_memory_info=system_memory,
            gpu_memory_infos=selected_gpu_infos,
            native_bridge_available=device_tigre_backend_info().available if config.gpu.use_gpu else False,
        )
        memory_lines.extend(["", *v3_memory_plan.report_lines()])
    memory_lines.extend(gpu_selection.warnings)
    if selected_gpu_infos:
        memory_lines.extend(
            [
                f"Selected GPU count: {len(selected_gpu_infos)}",
                "Selected GPUs: " + ", ".join(f"{info.gpu_id}: {info.name}" for info in selected_gpu_infos),
                f"Aggregate selected GPU memory free/total: {selected_gpu_total_free_gb:.2f} / {selected_gpu_total_total_gb:.2f} GB",
                f"Minimum per-GPU free/total across selection: {selected_gpu_min_free_gb:.2f} / {selected_gpu_min_total_gb:.2f} GB",
            ]
        )
    elif config.gpu.use_gpu:
        memory_lines.append("Selected GPU memory could not be queried with nvidia-smi.")
    if system_memory is not None:
        memory_lines.extend(
            [
                f"System RAM available/total: {system_memory.available_gb:.2f} / {system_memory.total_gb:.2f} GB",
                f"Minimum available RAM before TIGRE Atb: {minimum_available_ram_gb:.2f} GB",
            ]
        )
    init_mode = config.initialization.mode.lower()
    implicit_fdk_init = bool(run_mbir and not run_fdk and init_mode == "fdk")
    fdk_init_risky = False
    if implicit_fdk_init and streaming_mode:
        if selected_gpu_min_free_gb is not None:
            fdk_init_risky = fdk_init_estimate.gpu_operator_estimate_gb > 0.85 * selected_gpu_min_free_gb
        else:
            fdk_init_risky = fdk_init_estimate.gpu_operator_estimate_gb >= 8.0
    if fdk_init_risky:
        memory_lines.extend(
            [
                "",
                "FDK initialization fallback",
                "---------------------------",
                "Implicit FDK initialization will be skipped for this MBIR streaming run.",
                "Zero initialization will be used unless an existing FDK .npy is selected.",
            ]
        )
    gpu_lines = gpu_diagnostics(selected_gpu_ids or None, config.gpu.use_gpu)
    gpu_lines.extend(gpu_selection.warnings)
    gpu_lines.append(
        "TV/CG operations stay on NumPy arrays in the TIGRE path to avoid repeated CPU/GPU transfers around TIGRE calls."
    )
    if effective_solver == "tigre_zsharded_admm_gmres":
        gpu_lines.append(
            "V3 staged_tigre uses stock TIGRE Ax/matched Atb; device_tigre_hybrid is the production native "
            "host-canonical/cache-resident path; device_tigre_streamed is the legacy one-shard fallback; "
            "device_tigre_resident is used only when the full ADMM-GMRES state fits safely."
        )
    write_text_lines(folders.root / "diagnostics.txt", transpose_report + geom_lines + [""] + memory_lines + [""] + gpu_lines)
    if v3_memory_plan is not None:
        (folders.root / "v3_memory_plan.json").write_text(json.dumps(v3_memory_plan.to_dict(), indent=2), encoding="utf-8")
    log.extend(transpose_report + geom_lines + [""] + memory_lines + [""] + gpu_lines)

    fdk_volume = None
    mbir_result = None
    report_geometry_lines = transpose_report + geom_lines
    if preprocess_only:
        report = _report_lines(
            config,
            preprocessing.report_lines,
            report_geometry_lines,
            memory_lines,
            "Preprocess-only run completed.",
        )
        output.write_report(folders, report)
        return PipelineResult(folders, tuple(tigre_input.shape), None, None, report)

    if fdk_init_risky:
        log.write(
            "Skipping implicit FDK initialization for MBIR because TIGRE FDK uses a monolithic full-stack "
            "allocation that is likely to exceed available GPU memory."
        )
        log.write(
            "MBIR will use zero initialization for this run. This preserves the MBIR objective and projection "
            "streaming path, but may require more ADMM/CG iterations than FDK initialization."
        )

    if run_fdk or (run_mbir and init_mode == "fdk" and not fdk_init_risky):
        raise_if_cancelled(cancel_check, "FDK reconstruction cancelled before start.")
        if run_mbir and config.mbir.memory_mode in {"auto", "projection_streaming", "ordered_subsets"}:
            log.write(
                "Note: MBIR projection operations use memory-aware batching, but FDK initialization still uses TIGRE FDK. "
                "For very large scans, existing_fdk or zeros initialization may be more memory robust."
            )
        fdk_volume = run_fdk_reconstruction(
            tigre_input,
            angles,
            params,
            gpu_ids=selected_gpu_ids or None,
            use_gpu=config.gpu.use_gpu,
            progress=log.write,
            cancel_check=cancel_check,
        )
        output.save_volume_outputs(folders.fdk, "fdk_initial_volume", fdk_volume)
        save_volume_preview(folders.fdk / "fdk_preview.png", fdk_volume, "FDK initialization")
        log.write("Saved FDK initialization volume.")

    if run_mbir:
        raise_if_cancelled(cancel_check, "Cancelled before MBIR reconstruction.")
        if init_mode == "fdk":
            if fdk_volume is None:
                x0 = np.zeros(params.volume_voxels, dtype=np.float32)
                log.write("Using zero initialization for MBIR because FDK initialization was skipped.")
            else:
                x0 = fdk_volume
        else:
            x0 = fdk_initialization(
                tigre_input,
                angles,
                params,
                mode=config.initialization.mode,
                existing_path=config.initialization.fdk_volume_path,
                constant_value=config.initialization.constant_value,
                gpu_ids=selected_gpu_ids or None,
                use_gpu=config.gpu.use_gpu,
                progress=log.write,
                cancel_check=cancel_check,
            )
        if effective_solver == "pdhg_gpu_resident":
            from .gpu_pdhg_resident import GPUResidentPDHGReconstructor
            from .gpu_projector import DeviceProjectorUnavailable, TigreGPUProjectorBackend
            from .gpu_projector_matched import MatchedVoxelConeBeamProjectorBackend
            from .gpu_projector_leap import (
                LeapProjectorUnavailable,
                LeapTorchConeBeamProjectorBackend,
                require_leap_projector_adjointness,
            )
            from .gpu_runtime import create_gpu_runtime, runtime_report_lines

            checkpoint_metrics: list[object] = []

            def resident_progress(progress_event, volume=None) -> None:
                metrics = progress_event
                checkpoint_metrics.append(metrics)
                if mbir_progress_callback is not None:
                    preview_payload = volume if isinstance(volume, dict) else {}
                    if not preview_payload and volume is not None:
                        preview_request = mbir_preview_request_callback() if callable(mbir_preview_request_callback) else None
                        preview_image, preview_view, preview_slice_index, preview_slice_counts = extract_preview_slice_for_gui(
                            volume,
                            preview_request,
                        )
                        preview_payload = {
                            "preview_image": preview_image,
                            "preview_view": preview_view,
                            "preview_slice_index": preview_slice_index,
                            "preview_slice_counts": preview_slice_counts,
                        }
                    mbir_progress_callback(
                        {
                            "metrics": metrics,
                            "preview_image": preview_payload.get("preview_image"),
                            "preview_view": preview_payload.get("preview_view"),
                            "preview_slice_index": preview_payload.get("preview_slice_index"),
                            "preview_slice_counts": preview_payload.get(
                                "preview_slice_counts",
                                preview_slice_counts_for_shape(tuple(params.volume_voxels)),
                            ),
                            "solver": effective_solver,
                            "max_iterations": int(config.gpu_pdhg.max_iterations),
                        }
                    )

            runtime = create_gpu_runtime(
                config.gpu_pdhg.gpus,
                min_free_vram_gb=float(config.gpu_pdhg.min_free_vram_gb),
            )
            log.extend(runtime_report_lines(runtime))
            backend_name = str(config.gpu_pdhg.projector_backend or "matched_voxel").strip().lower()
            projector_requires_adjoint_guard = False
            if backend_name in {"matched", "matched_voxel", "tomoanchor_matched_voxel_projector", "custom_matched"}:
                projector = MatchedVoxelConeBeamProjectorBackend(
                    params,
                    angles,
                    cp=runtime.cp,
                    logger=log.write,
                )
            elif backend_name in {"leap", "leap_torch", "leap_cuda"}:
                try:
                    projector = LeapTorchConeBeamProjectorBackend(
                        params,
                        angles,
                        cp=runtime.cp,
                        gpu_index=runtime.gpu_ids[0] if runtime.gpu_ids else 0,
                        geometry_mode=str(config.gpu_pdhg.leap_geometry_mode),
                        logger=log.write,
                    )
                    projector_requires_adjoint_guard = True
                except LeapProjectorUnavailable as exc:
                    raise RuntimeError(str(exc)) from exc
            elif backend_name in {"astra", "astra_dlpack", "astra_cupy"}:
                raise RuntimeError(
                    "ASTRA has been removed as a production projector backend for pdhg_gpu_resident because "
                    "its 3-D CUDA FP/BP pair failed matched-adjoint diagnostics. "
                    "Use gpu_pdhg.projector_backend=matched_voxel."
                )
            elif backend_name in {"tigre", "tigre_device"}:
                try:
                    projector = TigreGPUProjectorBackend(
                        params,
                        angles,
                        allow_hybrid_staging=bool(config.gpu_pdhg.allow_hybrid_staging),
                    )
                except DeviceProjectorUnavailable as exc:
                    raise RuntimeError(str(exc)) from exc
            else:
                raise RuntimeError(f"Unknown GPU-resident projector backend: {config.gpu_pdhg.projector_backend}")
            try:
                if projector_requires_adjoint_guard:
                    if bool(config.gpu_pdhg.require_projector_adjointness):
                        require_leap_projector_adjointness(
                            projector,
                            max_relative_error=float(config.gpu_pdhg.max_adjointness_error),
                            allow_experimental=bool(config.gpu_pdhg.allow_experimental_projector),
                            logger=log.write,
                            trials=int(config.gpu_pdhg.leap_adjointness_trials),
                        )
                    elif not bool(config.gpu_pdhg.allow_experimental_projector):
                        raise RuntimeError(
                            "LEAP projector adjointness guard is disabled, but "
                            "gpu_pdhg.allow_experimental_projector is false. Enable the guard or explicitly allow "
                            "the experimental projector for debugging."
                        )
                    else:
                        log.write(
                            "Warning: LEAP projector adjointness guard is disabled. "
                            "The resident LEAP projector is experimental for final PDHG physics."
                        )
                solver = GPUResidentPDHGReconstructor(
                    projector,
                    config.gpu_pdhg,
                    mbir_config=config.mbir,
                    logger=log.write,
                    progress_callback=resident_progress,
                    preview_request_callback=mbir_preview_request_callback,
                    cancel_check=cancel_check,
                    runtime=runtime,
                )
                mbir_result = solver.reconstruct(tigre_input, x0=x0)
            finally:
                projector.close()
            output.save_volume_outputs(folders.mbir, "mbir_final_volume", mbir_result.volume)
            save_volume_preview(folders.mbir / "mbir_preview.png", mbir_result.volume, "TomoAnchor GPU-resident PDHG final")
            if fdk_volume is not None:
                save_volume_preview(
                    folders.mbir / "mbir_minus_fdk_preview.png",
                    mbir_result.volume - fdk_volume,
                    "GPU PDHG minus FDK",
                )
            write_metrics_csv(folders.metrics / "metrics.csv", mbir_result.metrics)
            save_metrics_plots(folders.metrics, mbir_result.metrics)
            log.write(f"GPU-resident MBIR finished: {mbir_result.message}")
            status = "Run completed."
            report = _report_lines(config, preprocessing.report_lines, report_geometry_lines, memory_lines, status)
            output.write_report(folders, report)
            return PipelineResult(folders, tuple(tigre_input.shape), fdk_volume, mbir_result, report)
        if effective_solver == "tigre_zsharded_admm_gmres":
            from .admm_tigre_zsharded import ZShardedTigreADMMGMRESReconstructor
            from .tigre_zsharded_operator import ZShardedTigreOperator

            shards = partition_volume_z(
                tuple(params.volume_voxels),
                v3_memory_plan.shard_count if v3_memory_plan is not None else config.zsharded_admm.shard_count,
                min_slices=1,
                gpu_ids=selected_gpu_ids,
            )
            zshard_plan = {
                "solver": "tigre_zsharded_admm_gmres",
                "residency_mode_requested": str(config.zsharded_admm.residency_mode),
                "residency_mode_effective": None if v3_memory_plan is None else v3_memory_plan.effective_mode,
                "execution_strategy": None if v3_memory_plan is None else v3_memory_plan.execution_strategy,
                "require_strict_gpu_residency": bool(config.zsharded_admm.require_strict_gpu_residency),
                "shards": [shard.to_dict() for shard in shards],
            }
            (folders.root / "zshard_plan.json").write_text(json.dumps(zshard_plan, indent=2), encoding="utf-8")

            operator = ZShardedTigreOperator(
                params,
                angles,
                shards,
                gpu_ids=selected_gpu_ids or None,
                use_gpu=config.gpu.use_gpu,
                projection_batch_size=int(config.zsharded_admm.projection_batch_size),
                residency_mode=str(config.zsharded_admm.residency_mode),
                require_strict_gpu_residency=bool(config.zsharded_admm.require_strict_gpu_residency),
                config=config.zsharded_admm,
                hybrid_plan=v3_memory_plan,
                logger=log.write,
                cancel_check=cancel_check,
            )
            operator_lines = operator.report_lines()
            try:
                diagnostic = operator.native_adjointness_diagnostic()
                operator_lines.extend(
                    [
                        "",
                        "TIGRE native adjointness diagnostic",
                        "-----------------------------------",
                        f"lhs=<A x,y>: {diagnostic['lhs']:.8g}",
                        f"rhs=<x,B y>: {diagnostic['rhs']:.8g}",
                        f"rhs/lhs ratio: {diagnostic['ratio']:.8g}",
                        f"relative error: {diagnostic['relative_error']:.8g}",
                    ]
                )
                if diagnostic["relative_error"] > float(config.zsharded_admm.max_adjointness_warning):
                    operator_lines.append(
                        "Warning: TIGRE Ax and matched Atb are not numerically adjoint within the configured warning threshold; "
                        "V3 uses GMRES because this pair may be unmatched."
                    )
            except Exception as exc:
                operator_lines.append(f"Warning: V3 operator adjointness diagnostic could not run: {exc}")
            write_text_lines(folders.root / "v3_operator_report.txt", operator_lines)
            log.extend(operator_lines)

            live_metrics: list[object] = []
            max_v3_iterations = int(
                config.zsharded_admm.max_admm_iterations
                if config.zsharded_admm.max_admm_iterations is not None
                else config.mbir.max_admm_iterations
            )

            def v3_progress(progress_event, volume=None) -> None:
                if isinstance(progress_event, dict) and progress_event.get("kind") == "gmres_progress":
                    if mbir_progress_callback is not None:
                        payload = dict(progress_event)
                        payload.setdefault("solver", effective_solver)
                        mbir_progress_callback(payload)
                    return
                metrics = progress_event
                preview_payload = volume if isinstance(volume, dict) else {}
                metrics_due = bool(preview_payload.get("metrics_due", True))
                preview_due = bool(preview_payload.get("preview_due", preview_payload.get("preview_image") is not None))
                checkpoint_due = bool(preview_payload.get("checkpoint_due", preview_payload.get("checkpoint_volume") is not None))
                if metrics_due:
                    live_metrics.append(metrics)
                    try:
                        paths = _save_v3_live_metrics(
                            folders,
                            live_metrics,
                            metrics,
                            solver=effective_solver,
                            max_iterations=max_v3_iterations,
                        )
                        log.write(
                            "Saved V3 live metrics: "
                            f"iteration {int(metrics.iteration)} -> {paths['metrics_csv']}"
                        )
                    except Exception as exc:
                        log.write(f"Warning: failed to save V3 live metrics at iteration {int(metrics.iteration)}: {exc}")
                if preview_due and preview_payload.get("preview_image") is not None:
                    try:
                        paths = _save_v3_live_preview(
                            folders,
                            metrics,
                            preview_payload,
                            solver=effective_solver,
                            max_iterations=max_v3_iterations,
                        )
                        log.write(
                            "Saved V3 live preview: "
                            f"iteration {int(metrics.iteration)} -> {paths['preview_latest_png']}"
                        )
                    except Exception as exc:
                        log.write(f"Warning: failed to save V3 live preview at iteration {int(metrics.iteration)}: {exc}")
                if checkpoint_due and preview_payload.get("checkpoint_volume") is not None:
                    try:
                        paths = _save_v3_live_checkpoint(
                            output,
                            folders,
                            np.asarray(preview_payload["checkpoint_volume"], dtype=np.float32),
                            fdk_volume,
                            metrics,
                            solver=effective_solver,
                            max_iterations=max_v3_iterations,
                        )
                        status = (
                            f"V3 checkpoint saved after iteration {int(metrics.iteration)}/{max_v3_iterations}. "
                            "Run still in progress."
                        )
                        output.write_report(folders, _report_lines(config, preprocessing.report_lines, report_geometry_lines, memory_lines, status))
                        log.write(
                            "Saved V3 checkpoint: "
                            f"iteration {int(metrics.iteration)} -> {paths['checkpoint_latest_npy']}"
                        )
                    except Exception as exc:
                        log.write(f"Warning: failed to save V3 checkpoint at iteration {int(metrics.iteration)}: {exc}")
                if mbir_progress_callback is None:
                    return
                mbir_progress_callback(
                    {
                        "metrics": metrics,
                        "preview_image": preview_payload.get("preview_image"),
                        "preview_view": preview_payload.get("preview_view"),
                        "preview_slice_index": preview_payload.get("preview_slice_index"),
                        "preview_slice_counts": preview_payload.get(
                            "preview_slice_counts",
                            preview_slice_counts_for_shape(tuple(params.volume_voxels)),
                        ),
                        "solver": effective_solver,
                        "max_iterations": max_v3_iterations,
                    }
                )

            try:
                solver = ZShardedTigreADMMGMRESReconstructor(
                    operator,
                    config.zsharded_admm,
                    mbir_config=config.mbir,
                    logger=log.write,
                    progress_callback=v3_progress,
                    preview_request_callback=mbir_preview_request_callback,
                    cancel_check=cancel_check,
                )
                projection_weights = _load_v3_projection_weights(config)
                mbir_result = solver.reconstruct(tigre_input, x0=x0, projection_weights=projection_weights)
                log.write(
                    "V3 TIGRE operator timing: "
                    f"forward {operator.timing.forward_calls} calls / {operator.timing.forward_seconds:.2f} s, "
                    f"backproject {operator.timing.backproject_calls} calls / {operator.timing.backproject_seconds:.2f} s, "
                    f"H2D volume {operator.timing.h2d_volume_gib:.2f} GiB, "
                    f"D2H volume {operator.timing.d2h_volume_gib:.2f} GiB, "
                    f"H2D projection {operator.timing.h2d_projection_gib:.2f} GiB, "
                    f"D2H projection {operator.timing.d2h_projection_gib:.2f} GiB, "
                    f"cache hits/misses {operator.timing.device_cache_hits}/{operator.timing.device_cache_misses}, "
                    f"buffer reuses/allocations {operator.timing.buffer_reuses}/{operator.timing.buffer_allocations}, "
                    f"pool trims {operator.timing.pool_trims}"
                )
            finally:
                operator.close()
            output.save_volume_outputs(folders.mbir, "mbir_final_volume", mbir_result.volume)
            save_volume_preview(folders.mbir / "mbir_preview.png", mbir_result.volume, "TomoAnchor V3 ADMM-GMRES final")
            if fdk_volume is not None:
                save_volume_preview(
                    folders.mbir / "mbir_minus_fdk_preview.png",
                    mbir_result.volume - fdk_volume,
                    "V3 ADMM-GMRES minus FDK",
                )
            write_metrics_csv(folders.metrics / "metrics.csv", mbir_result.metrics)
            save_metrics_plots(folders.metrics, mbir_result.metrics)
            log.write(f"V3 z-sharded ADMM-GMRES finished: {mbir_result.message}")
            status = "Run completed."
            report = _report_lines(config, preprocessing.report_lines, report_geometry_lines, memory_lines, status)
            output.write_report(folders, report)
            return PipelineResult(folders, tuple(tigre_input.shape), fdk_volume, mbir_result, report)
        operator = TigreConeBeamOperator(
            params,
            angles,
            gpu_ids=selected_gpu_ids or None,
            use_gpu=config.gpu.use_gpu,
            memory_mode=operator_memory_mode,
            projection_batch_size=effective_projection_batch_size,
            ordered_subset_count=config.mbir.ordered_subset_count,
            logger=log.write,
            cancel_check=cancel_check,
        )
        try:
            log.write(
                "MBIR operator configured: "
                f"mode={operator.memory_mode}, batch_size={operator.projection_batch_size}, "
                f"ordered_subsets={operator.ordered_subset_count}"
            )
            checkpoint_metrics: list[object] = []
            checkpoint_period = max(1, int(config.mbir.save_every))

            def save_mbir_checkpoint(volume: np.ndarray, iteration: int) -> None:
                output.save_volume_outputs(folders.mbir, "mbir_final_volume", volume, save_tif=False)
                save_volume_preview(folders.mbir / "mbir_preview.png", volume, "TomoAnchor MBIR checkpoint")
                if fdk_volume is not None:
                    save_volume_preview(
                        folders.mbir / "mbir_minus_fdk_preview.png",
                        volume - fdk_volume,
                        "MBIR minus FDK",
                    )
                write_metrics_csv(folders.metrics / "metrics.csv", checkpoint_metrics)
                save_metrics_plots(folders.metrics, checkpoint_metrics)
                checkpoint_report = _report_lines(
                    config,
                    preprocessing.report_lines,
                    report_geometry_lines,
                    memory_lines,
                    (
                        f"MBIR checkpoint saved after iteration {iteration}/{int(config.mbir.max_admm_iterations)}. "
                        "Run still in progress."
                    ),
                )
                output.write_report(folders, checkpoint_report)

            def solver_progress(progress_event, volume=None) -> None:
                if isinstance(progress_event, dict) and progress_event.get("kind") == "cg_progress":
                    if mbir_progress_callback is not None:
                        payload = dict(progress_event)
                        payload.setdefault("solver", effective_solver)
                        mbir_progress_callback(payload)
                    return
                metrics = progress_event
                checkpoint_metrics.append(metrics)
                if volume is not None and int(metrics.iteration) % checkpoint_period == 0:
                    try:
                        save_mbir_checkpoint(np.asarray(volume, dtype=np.float32), int(metrics.iteration))
                        log.write(
                            "Saved MBIR checkpoint: "
                            f"iteration {int(metrics.iteration)} -> {folders.mbir / 'mbir_final_volume.npy'}"
                        )
                    except Exception as exc:
                        log.write(f"Warning: failed to save MBIR checkpoint at iteration {int(metrics.iteration)}: {exc}")
                if mbir_progress_callback is None:
                    return
                preview_image = None
                preview_view = None
                preview_slice_index = None
                preview_slice_counts = None
                preview_period = checkpoint_period
                if metrics.iteration == 1 or metrics.iteration % preview_period == 0:
                    preview_request = mbir_preview_request_callback() if callable(mbir_preview_request_callback) else None
                    preview_image, preview_view, preview_slice_index, preview_slice_counts = extract_preview_slice_for_gui(
                        volume,
                        preview_request,
                    )
                mbir_progress_callback(
                    {
                        "metrics": metrics,
                        "preview_image": preview_image,
                        "preview_view": preview_view,
                        "preview_slice_index": preview_slice_index,
                        "preview_slice_counts": preview_slice_counts,
                        "solver": effective_solver,
                        "max_iterations": int(config.mbir.max_admm_iterations),
                    }
                )

            if effective_solver == "pdhg_low_memory":
                solver_class = PDHGTVMBIRReconstructor
            elif effective_solver == "streaming_subset_tv":
                solver_class = StreamingSubsetTVReconstructor
            else:
                solver_class = ADMMTVMBIRReconstructor
            solver = solver_class(
                operator,
                config.mbir,
                logger=log.write,
                progress_callback=solver_progress,
                cancel_check=cancel_check,
            )
            mbir_result = solver.reconstruct(tigre_input, x0=x0)
            log.write(
                "TIGRE operator timing: "
                f"forward {operator.timing.forward_calls} calls / {operator.timing.forward_seconds:.2f} s, "
                f"backproject {operator.timing.backproject_calls} calls / {operator.timing.backproject_seconds:.2f} s"
            )
            output.save_volume_outputs(folders.mbir, "mbir_final_volume", mbir_result.volume)
            save_volume_preview(folders.mbir / "mbir_preview.png", mbir_result.volume, "TomoAnchor MBIR final")
            if fdk_volume is not None:
                save_volume_preview(
                    folders.mbir / "mbir_minus_fdk_preview.png",
                    mbir_result.volume - fdk_volume,
                    "MBIR minus FDK",
                )
            write_metrics_csv(folders.metrics / "metrics.csv", mbir_result.metrics)
            save_metrics_plots(folders.metrics, mbir_result.metrics)
            log.write(f"MBIR finished: {mbir_result.message}")
        finally:
            operator.close()

    status = "Run completed."
    report = _report_lines(config, preprocessing.report_lines, report_geometry_lines, memory_lines, status)
    output.write_report(folders, report)
    return PipelineResult(folders, tuple(tigre_input.shape), fdk_volume, mbir_result, report)


def _report_lines(
    config: AppConfig,
    preprocessing_lines: list[str],
    geometry_lines: list[str],
    memory_lines: list[str],
    status: str,
) -> list[str]:
    return [
        "# TomoAnchor Reconstruction Report",
        "",
        status,
        "",
        "## Input",
        "",
        f"- Projection folder: `{config.input.projection_folder}`",
        f"- Flat folder: `{config.input.flat_folder}`",
        f"- Dark folder: `{config.input.dark_folder}`",
        f"- Metadata path: `{config.input.metadata_path}`",
        "",
        "## Preprocessing",
        "",
        *[f"- {line}" if line else "" for line in preprocessing_lines],
        "",
        "## Geometry",
        "",
        *[f"- {line}" if line else "" for line in geometry_lines],
        "",
        "## Memory and Execution",
        "",
        *[f"- {line}" if line else "" for line in memory_lines],
        "",
        "## Reuse From FDK",
        "",
        "- CSV metadata validation, duplicate endpoint handling, and angle sign convention.",
        "- TIFF stack loading, binning, flat-field correction, and line-integral conversion.",
        "- Detector-offset center correction and per-projection drift correction conventions.",
        "- TIGRE geometry mapping with Zeiss effective object-plane pixel handling.",
    ]


def _normalize_solver(value: str) -> str:
    solver = str(value or "auto").strip().lower()
    if solver in {"auto", "automatic"}:
        return "auto"
    if solver in {"admm", "admm_cg", "cg"}:
        return "admm"
    if solver in {"pdhg", "pdhg_low_memory", "low_memory", "chambolle_pock", "cp"}:
        return "pdhg_low_memory"
    if solver in {"pdhg_gpu_resident", "gpu_resident_pdhg", "resident_pdhg", "gpu_pdhg"}:
        return "pdhg_gpu_resident"
    if solver in {"tigre_zsharded_admm_gmres", "zsharded_admm_gmres", "admm_gmres_zsharded", "tomoanchor_v3"}:
        return "tigre_zsharded_admm_gmres"
    if solver in {"subset_tv", "streaming_subset_tv", "os_tv", "os_tv_low_memory", "sart_tv"}:
        return "streaming_subset_tv"
    raise ValueError(f"Unknown MBIR solver: {value}")


def _load_v3_projection_weights(config: AppConfig) -> np.ndarray | None:
    use_weights = config.zsharded_admm.use_projection_weights
    if use_weights is None:
        use_weights = bool(config.mbir.use_weights)
    if not use_weights:
        return None
    if not config.mbir.weight_file:
        raise ValueError("V3 projection weights were enabled, but mbir.weight_file is not configured.")
    path = Path(config.mbir.weight_file)
    if path.suffix.lower() == ".npy":
        return np.ascontiguousarray(np.load(path), dtype=np.float32)
    return np.ascontiguousarray(np.loadtxt(path), dtype=np.float32)
