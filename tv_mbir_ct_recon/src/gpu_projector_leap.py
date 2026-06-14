from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np

from .geometry_tigre import GeometryParams
from .gpu_projector import DeviceProjectorUnavailable
from .gpu_runtime import require_cupy


class LeapProjectorUnavailable(DeviceProjectorUnavailable):
    pass


@dataclass(frozen=True)
class LeapTorchCapability:
    torch: Any
    leapctype: Any
    leaptorch: Any | None
    gpu_index: int
    device: Any


@dataclass(frozen=True)
class LeapModularGeometrySpec:
    source_positions: np.ndarray
    detector_centers: np.ndarray
    row_vectors: np.ndarray
    col_vectors: np.ndarray
    pixel_height: float
    pixel_width: float
    detector_shape: tuple[int, int]
    volume_shape_zyx: tuple[int, int, int]
    volume_shape_xyz: tuple[int, int, int]
    voxel_width: float
    voxel_height: float
    volume_offset_xyz: tuple[float, float, float]


@dataclass(frozen=True)
class LeapConeBeamGeometrySpec:
    num_angles: int
    detector_shape: tuple[int, int]
    pixel_height: float
    pixel_width: float
    center_row: float
    center_col: float
    phis_degrees: np.ndarray
    source_origin_distance: float
    source_detector_distance: float
    tau: float
    volume_shape_zyx: tuple[int, int, int]
    volume_shape_xyz: tuple[int, int, int]
    voxel_width: float
    voxel_height: float
    volume_offset_xyz: tuple[float, float, float]


@dataclass(frozen=True)
class LeapAdjointTrial:
    lhs: float
    rhs: float
    ratio: float
    relative_error: float


@dataclass(frozen=True)
class LeapAdjointnessReport:
    backend_name: str
    geometry_mode: str
    volume_shape: tuple[int, int, int]
    projection_shape: tuple[int, int, int]
    trials: tuple[LeapAdjointTrial, ...]

    @property
    def max_relative_error(self) -> float:
        return max((trial.relative_error for trial in self.trials), default=float("inf"))

    def passes(self, max_relative_error: float) -> bool:
        return self.max_relative_error <= float(max_relative_error)

    def summary_lines(self) -> list[str]:
        lines = [
            "LEAP Torch projector adjointness diagnostic",
            "------------------------------------------",
            f"Backend: {self.backend_name}",
            f"Geometry mode: {self.geometry_mode}",
            f"Volume shape: {self.volume_shape}",
            f"Projection shape: {self.projection_shape}",
        ]
        for index, trial in enumerate(self.trials):
            lines.append(
                f"Trial {index}: lhs={trial.lhs:.8g}, rhs={trial.rhs:.8g}, "
                f"ratio={trial.ratio:.8g}, relative_error={trial.relative_error:.8g}"
            )
        lines.append(f"Max relative error: {self.max_relative_error:.8g}")
        return lines


def require_leap_torch(gpu_index: int = 0) -> LeapTorchCapability:
    try:
        import torch
    except Exception as exc:  # pragma: no cover - depends on optional PyTorch
        raise LeapProjectorUnavailable(
            "pdhg_gpu_resident with projector_backend=leap_torch requires PyTorch with CUDA support. "
            "Install torch in the active environment before using the LEAP backend."
        ) from exc
    if not bool(torch.cuda.is_available()):
        raise LeapProjectorUnavailable(
            "pdhg_gpu_resident with projector_backend=leap_torch requires torch.cuda.is_available() to be true."
        )
    if int(gpu_index) >= int(torch.cuda.device_count()):
        raise LeapProjectorUnavailable(
            f"Requested LEAP GPU {int(gpu_index)} but PyTorch only reports {int(torch.cuda.device_count())} CUDA device(s)."
        )
    try:
        import leapctype
    except Exception as exc:  # pragma: no cover - depends on optional LEAP
        raise LeapProjectorUnavailable(
            "pdhg_gpu_resident with projector_backend=leap_torch requires LEAP with CUDA/PyTorch support "
            "(the Python module 'leapctype' was not importable)."
        ) from exc
    try:
        import leaptorch
    except Exception:  # pragma: no cover - leaptorch may not be needed for leapctype tensor calls
        leaptorch = None
    device = torch.device(f"cuda:{int(gpu_index)}")
    return LeapTorchCapability(torch=torch, leapctype=leapctype, leaptorch=leaptorch, gpu_index=int(gpu_index), device=device)


def cupy_to_torch_view(array: Any, torch_module: Any | None = None):
    if not bool(getattr(array, "flags", {}).c_contiguous):
        raise ValueError(f"CuPy array must be C-contiguous for zero-copy Torch view, got shape {tuple(array.shape)}.")
    if str(array.dtype) != "float32":
        raise TypeError(f"CuPy array must be float32 for LEAP Torch projection, got {array.dtype}.")
    torch = torch_module
    if torch is None:
        try:
            import torch as torch_module_import
        except Exception as exc:  # pragma: no cover - optional dependency
            raise LeapProjectorUnavailable("PyTorch is required for CuPy to Torch DLPack interop.") from exc
        torch = torch_module_import
    from_dlpack = torch.utils.dlpack.from_dlpack
    try:
        tensor = from_dlpack(array)
    except TypeError:
        tensor = from_dlpack(array.toDlpack())
    if not bool(tensor.is_cuda):
        raise LeapProjectorUnavailable("CuPy to Torch DLPack conversion did not produce a CUDA tensor.")
    if not bool(tensor.is_contiguous()):
        raise ValueError("CuPy to Torch DLPack conversion produced a non-contiguous tensor.")
    return tensor


def leap_modular_geometry_from_tomoanchor(params: GeometryParams, angles_rad: Sequence[float]) -> LeapModularGeometrySpec:
    _validate_leap_volume_voxels(params)
    rows, cols = (int(value) for value in params.detector_pixels)
    d_v, d_u = (float(value) for value in params.detector_pixel_size_mm)
    dso = float(params.source_origin_distance_mm)
    dsd = float(params.source_detector_distance_mm)
    odd = dsd - dso
    off_v_mm, off_u_mm = _detector_offsets_mm(params)
    angles = np.asarray(angles_rad, dtype=np.float64).reshape(-1)
    source_positions = np.zeros((len(angles), 3), dtype=np.float32)
    detector_centers = np.zeros((len(angles), 3), dtype=np.float32)
    row_vectors = np.zeros((len(angles), 3), dtype=np.float32)
    col_vectors = np.zeros((len(angles), 3), dtype=np.float32)
    for index, theta in enumerate(angles):
        sin_t = float(np.sin(theta))
        cos_t = float(np.cos(theta))
        source = np.asarray([sin_t * dso, -cos_t * dso, 0.0], dtype=np.float64)
        detector = np.asarray([-sin_t * odd, cos_t * odd, 0.0], dtype=np.float64)
        col = np.asarray([cos_t, sin_t, 0.0], dtype=np.float64)
        row = np.asarray([0.0, 0.0, 1.0], dtype=np.float64)
        detector = detector + off_u_mm * col + off_v_mm * row
        source_positions[index] = source.astype(np.float32)
        detector_centers[index] = detector.astype(np.float32)
        row_vectors[index] = row.astype(np.float32)
        col_vectors[index] = col.astype(np.float32)
    return LeapModularGeometrySpec(
        source_positions=np.ascontiguousarray(source_positions, dtype=np.float32),
        detector_centers=np.ascontiguousarray(detector_centers, dtype=np.float32),
        row_vectors=np.ascontiguousarray(row_vectors, dtype=np.float32),
        col_vectors=np.ascontiguousarray(col_vectors, dtype=np.float32),
        pixel_height=d_v,
        pixel_width=d_u,
        detector_shape=(rows, cols),
        volume_shape_zyx=tuple(int(value) for value in params.volume_voxels),
        volume_shape_xyz=_volume_shape_xyz(params),
        voxel_width=_voxel_width(params),
        voxel_height=float(params.voxel_size_mm[0]),
        volume_offset_xyz=_volume_offset_xyz(params),
    )


def leap_conebeam_geometry_from_tomoanchor(params: GeometryParams, angles_rad: Sequence[float]) -> LeapConeBeamGeometrySpec:
    _validate_leap_volume_voxels(params)
    rows, cols = (int(value) for value in params.detector_pixels)
    d_v, d_u = (float(value) for value in params.detector_pixel_size_mm)
    off_v_mm, off_u_mm = _detector_offsets_mm(params)
    center_row = (rows - 1) / 2.0 - off_v_mm / d_v
    center_col = (cols - 1) / 2.0 - off_u_mm / d_u
    angles = np.asarray(angles_rad, dtype=np.float32).reshape(-1)
    return LeapConeBeamGeometrySpec(
        num_angles=int(len(angles)),
        detector_shape=(rows, cols),
        pixel_height=d_v,
        pixel_width=d_u,
        center_row=float(center_row),
        center_col=float(center_col),
        phis_degrees=np.ascontiguousarray(np.rad2deg(angles).astype(np.float32), dtype=np.float32),
        source_origin_distance=float(params.source_origin_distance_mm),
        source_detector_distance=float(params.source_detector_distance_mm),
        tau=0.0,
        volume_shape_zyx=tuple(int(value) for value in params.volume_voxels),
        volume_shape_xyz=_volume_shape_xyz(params),
        voxel_width=_voxel_width(params),
        voxel_height=float(params.voxel_size_mm[0]),
        volume_offset_xyz=_volume_offset_xyz(params),
    )


class LeapTorchConeBeamProjectorBackend:
    """LEAP/PyTorch GPU-resident cone-beam projector backend.

    External TomoAnchor arrays stay in canonical `(angles, rows, cols)` and
    `(z, y, x)` layout. The backend uses zero-copy CuPy to Torch DLPack views
    and passes contiguous CUDA float32 tensors to LEAP.
    """

    projection_layout = "tomo_canonical_angles_rows_cols"

    def __init__(
        self,
        params: GeometryParams,
        angles_rad: Sequence[float],
        *,
        cp: Any | None = None,
        gpu_index: int = 0,
        geometry_mode: str = "modular",
        logger: Callable[[str], None] | None = None,
    ) -> None:
        self.cp = cp or require_cupy()
        self.params = params
        self.angles = np.ascontiguousarray(angles_rad, dtype=np.float32)
        self.gpu_index = int(gpu_index)
        self.geometry_mode = str(geometry_mode or "modular").strip().lower()
        if self.geometry_mode not in {"modular", "cone", "conebeam"}:
            raise ValueError(f"Unknown LEAP geometry mode: {geometry_mode}")
        self.logger = logger
        self.capability = require_leap_torch(self.gpu_index)
        self.torch = self.capability.torch
        self.leapctype = self.capability.leapctype
        self.volume_shape = tuple(int(value) for value in params.volume_voxels)
        self.projection_shape = (len(self.angles), int(params.detector_pixels[0]), int(params.detector_pixels[1]))
        self._models: dict[tuple[int, ...], Any] = {}
        self._g_batch_dev = None
        self._log_geometry_diagnostics()

    def forward_batch(self, x_dev_cupy: Any, angle_indices: slice | Sequence[int], out_y_batch_dev_cupy: Any) -> None:
        indices = self._normalize_batch(angle_indices)
        self._require_cupy_array(x_dev_cupy, self.volume_shape, "x_dev_cupy")
        self._require_cupy_array(
            out_y_batch_dev_cupy,
            (len(indices), self.projection_shape[1], self.projection_shape[2]),
            "out_y_batch_dev_cupy",
        )
        out_y_batch_dev_cupy.fill(0)
        model = self._model_for_indices(indices)
        x_torch = cupy_to_torch_view(x_dev_cupy, self.torch)
        y_torch = cupy_to_torch_view(out_y_batch_dev_cupy, self.torch)
        self._synchronize_before_leap()
        model.project(y_torch, x_torch)
        self._synchronize_after_leap()

    def backproject_batch(
        self,
        q_batch_dev_cupy: Any,
        angle_indices: slice | Sequence[int],
        out_g_dev_cupy: Any,
        *,
        accumulate: bool = True,
    ) -> None:
        indices = self._normalize_batch(angle_indices)
        self._require_cupy_array(
            q_batch_dev_cupy,
            (len(indices), self.projection_shape[1], self.projection_shape[2]),
            "q_batch_dev_cupy",
        )
        self._require_cupy_array(out_g_dev_cupy, self.volume_shape, "out_g_dev_cupy")
        model = self._model_for_indices(indices)
        g_batch = self._gradient_temp()
        g_batch.fill(0)
        q_torch = cupy_to_torch_view(q_batch_dev_cupy, self.torch)
        g_torch = cupy_to_torch_view(g_batch, self.torch)
        self._synchronize_before_leap()
        model.backproject(q_torch, g_torch)
        self._synchronize_after_leap()
        if accumulate:
            out_g_dev_cupy[...] += g_batch
        else:
            out_g_dev_cupy[...] = g_batch

    def estimate_memory(self, batch_views: int) -> dict[str, float]:
        nz, ny, nx = self.volume_shape
        rows, cols = self.projection_shape[1:]
        volume_gb = nz * ny * nx * 4.0 / 1024.0**3
        projection_gb = max(1, int(batch_views)) * rows * cols * 4.0 / 1024.0**3
        return {"leap_projection_batch_gb": projection_gb, "leap_gradient_batch_gb": volume_gb}

    def diagnostic_report_lines(self) -> list[str]:
        lines = [
            "LEAP Torch projector",
            "--------------------",
            f"Geometry mode: {self.geometry_mode}",
            f"Projection layout: {self.projection_shape} as (angles, rows, cols)",
            f"Volume layout: {self.volume_shape} as (z, y, x)",
            f"GPU index: {self.gpu_index}",
            f"Input angle range: {float(np.rad2deg(np.min(self.angles))):.6g} to {float(np.rad2deg(np.max(self.angles))):.6g} degrees",
            "First angles: " + np.array2string(np.rad2deg(self.angles[:5]), precision=6, separator=", "),
        ]
        if self.geometry_mode == "modular":
            spec = leap_modular_geometry_from_tomoanchor(self.params, self.angles[: min(2, len(self.angles))])
            if spec.source_positions.size:
                lines.append("First source position: " + np.array2string(spec.source_positions[0], precision=6, separator=", "))
                lines.append("First detector center: " + np.array2string(spec.detector_centers[0], precision=6, separator=", "))
                lines.append("First detector row vector: " + np.array2string(spec.row_vectors[0], precision=6, separator=", "))
                lines.append("First detector column vector: " + np.array2string(spec.col_vectors[0], precision=6, separator=", "))
        else:
            spec = leap_conebeam_geometry_from_tomoanchor(self.params, self.angles)
            lines.append(f"centerRow={spec.center_row:.6g}, centerCol={spec.center_col:.6g}, tau={spec.tau:.6g}")
        return lines

    def close(self) -> None:
        self._models.clear()
        self._g_batch_dev = None

    def _model_for_indices(self, indices: tuple[int, ...]):
        if len(indices) == 0:
            raise ValueError("LEAP projection batch cannot be empty.")
        cached = self._models.get(indices)
        if cached is None:
            cached = self._create_model_for_indices(indices)
            self._models[indices] = cached
        return cached

    def _create_model_for_indices(self, indices: tuple[int, ...]):
        model = self.leapctype.tomographicModels()
        if hasattr(model, "set_gpus"):
            model.set_gpus([int(self.gpu_index)])
        batch_angles = self.angles[list(indices)]
        if self.geometry_mode == "modular":
            spec = leap_modular_geometry_from_tomoanchor(self.params, batch_angles)
            rows, cols = spec.detector_shape
            ok = model.set_modularbeam(
                len(batch_angles),
                rows,
                cols,
                spec.pixel_height,
                spec.pixel_width,
                spec.source_positions,
                spec.detector_centers,
                spec.row_vectors,
                spec.col_vectors,
            )
            self._raise_if_false(ok, "LEAP set_modularbeam rejected the TomoAnchor geometry.")
            self._set_model_volume(model, spec.volume_shape_xyz, spec.voxel_width, spec.voxel_height, spec.volume_offset_xyz)
        else:
            spec = leap_conebeam_geometry_from_tomoanchor(self.params, batch_angles)
            rows, cols = spec.detector_shape
            ok = model.set_conebeam(
                spec.num_angles,
                rows,
                cols,
                spec.pixel_height,
                spec.pixel_width,
                spec.center_row,
                spec.center_col,
                spec.phis_degrees,
                spec.source_origin_distance,
                spec.source_detector_distance,
                spec.tau,
            )
            self._raise_if_false(ok, "LEAP set_conebeam rejected the TomoAnchor geometry.")
            self._set_model_volume(model, spec.volume_shape_xyz, spec.voxel_width, spec.voxel_height, spec.volume_offset_xyz)
        return model

    def _set_model_volume(
        self,
        model: Any,
        volume_shape_xyz: tuple[int, int, int],
        voxel_width: float,
        voxel_height: float,
        offset_xyz: tuple[float, float, float],
    ) -> None:
        nx, ny, nz = volume_shape_xyz
        offset_x, offset_y, offset_z = offset_xyz
        ok = model.set_volume(nx, ny, nz, voxel_width, voxel_height, offset_x, offset_y, offset_z)
        self._raise_if_false(ok, "LEAP set_volume rejected the TomoAnchor volume geometry.")

    def _gradient_temp(self):
        if self._g_batch_dev is None:
            self._g_batch_dev = self.cp.empty(self.volume_shape, dtype=self.cp.float32)
        return self._g_batch_dev

    def _normalize_batch(self, angle_indices: slice | Sequence[int]) -> tuple[int, ...]:
        if isinstance(angle_indices, slice):
            start = 0 if angle_indices.start is None else int(angle_indices.start)
            stop = len(self.angles) if angle_indices.stop is None else int(angle_indices.stop)
            step = 1 if angle_indices.step is None else int(angle_indices.step)
            return tuple(range(start, stop, step))
        return tuple(int(index) for index in angle_indices)

    def _require_cupy_array(self, array: Any, shape: tuple[int, ...], name: str) -> None:
        if not isinstance(array, self.cp.ndarray):
            raise LeapProjectorUnavailable(f"{name} must be a CuPy device array for LEAP Torch projection.")
        if tuple(int(value) for value in array.shape) != tuple(int(value) for value in shape):
            raise ValueError(f"{name} has shape {tuple(array.shape)}, expected {shape}.")
        if array.dtype != self.cp.float32:
            raise TypeError(f"{name} must be float32 for LEAP, got {array.dtype}.")
        if not bool(array.flags.c_contiguous):
            raise ValueError(f"{name} must be C-contiguous before zero-copy LEAP projection.")

    def _synchronize_before_leap(self) -> None:
        self.cp.cuda.get_current_stream().synchronize()
        self.torch.cuda.synchronize(self.gpu_index)

    def _synchronize_after_leap(self) -> None:
        self.torch.cuda.synchronize(self.gpu_index)
        self.cp.cuda.get_current_stream().synchronize()

    def _log_geometry_diagnostics(self) -> None:
        if self.logger is None:
            return
        for line in self.diagnostic_report_lines():
            self.logger(line)

    @staticmethod
    def _raise_if_false(value: Any, message: str) -> None:
        if value is False:
            raise LeapProjectorUnavailable(message)


def run_leap_adjointness(
    backend: LeapTorchConeBeamProjectorBackend,
    *,
    trials: int = 3,
    seed: int = 1234,
) -> LeapAdjointnessReport:
    cp = backend.cp
    rng = np.random.default_rng(seed)
    trial_results: list[LeapAdjointTrial] = []
    for _index in range(max(1, int(trials))):
        x_np = rng.standard_normal(backend.volume_shape).astype(np.float32)
        y_np = rng.standard_normal(backend.projection_shape).astype(np.float32)
        x_dev = cp.asarray(x_np, dtype=cp.float32)
        y_dev = cp.asarray(y_np, dtype=cp.float32)
        ax_dev = cp.zeros(backend.projection_shape, dtype=cp.float32)
        aty_dev = cp.zeros(backend.volume_shape, dtype=cp.float32)
        backend.forward_batch(x_dev, slice(0, backend.projection_shape[0]), ax_dev)
        backend.backproject_batch(y_dev, slice(0, backend.projection_shape[0]), aty_dev, accumulate=False)
        lhs = float(cp.sum(ax_dev * y_dev).get())
        rhs = float(cp.sum(x_dev * aty_dev).get())
        ratio = rhs / lhs if abs(lhs) > 1.0e-12 else float("nan")
        relative_error = abs(lhs - rhs) / max(abs(lhs), abs(rhs), 1.0)
        trial_results.append(
            LeapAdjointTrial(lhs=lhs, rhs=rhs, ratio=float(ratio), relative_error=float(relative_error))
        )
    return LeapAdjointnessReport(
        backend_name="leap_torch",
        geometry_mode=backend.geometry_mode,
        volume_shape=backend.volume_shape,
        projection_shape=backend.projection_shape,
        trials=tuple(trial_results),
    )


def require_leap_projector_adjointness(
    backend: LeapTorchConeBeamProjectorBackend,
    *,
    max_relative_error: float,
    allow_experimental: bool,
    logger: Callable[[str], None] | None = None,
    trials: int = 3,
) -> LeapAdjointnessReport:
    report = run_leap_adjointness(backend, trials=trials)
    if logger is not None:
        for line in report.summary_lines():
            logger(line)
    if report.passes(max_relative_error):
        return report
    message = (
        "LEAP Torch projector failed matched-adjoint calibration: "
        f"max relative error {report.max_relative_error:.4g} exceeds {float(max_relative_error):.4g}."
    )
    if allow_experimental:
        if logger is not None:
            logger("Warning: " + message)
        return report
    raise LeapProjectorUnavailable(message + " Set gpu_pdhg.allow_experimental_projector=true only for debugging.")


def check_leap_torch_support(gpu_index: int = 0) -> list[str]:
    capability = require_leap_torch(gpu_index)
    lines = [
        "PyTorch CUDA is available.",
        "LEAP leapctype import succeeded.",
        f"Using CUDA device {int(gpu_index)}: {capability.torch.cuda.get_device_name(int(gpu_index))}",
    ]
    if capability.leaptorch is not None:
        lines.append("LEAP leaptorch import succeeded.")
    else:
        lines.append("LEAP leaptorch import is unavailable; using leapctype tensor project/backproject calls.")
    return lines


def _detector_offsets_mm(params: GeometryParams) -> tuple[float, float]:
    d_v, d_u = (float(value) for value in params.detector_pixel_size_mm)
    off_v_mm = float(params.detector_offset_pixels[0]) * d_v
    off_u_mm = float(params.detector_offset_pixels[1]) * d_u
    if params.use_center_correction and params.center_offset_method == "detector_offset":
        off_u_mm += float(params.center_shift_sign) * float(params.center_offset_pixels) * d_u
    if params.use_center_correction and params.center_offset_method == "image_shift":
        raise LeapProjectorUnavailable(
            "pdhg_gpu_resident with LEAP currently supports center_offset_method='detector_offset'. "
            "The 'image_shift' center correction mode is rejected until validated for LEAP."
        )
    return off_v_mm, off_u_mm


def _validate_leap_volume_voxels(params: GeometryParams) -> None:
    dz, dy, dx = (float(value) for value in params.voxel_size_mm)
    if dx <= 0.0 or dy <= 0.0 or dz <= 0.0:
        raise ValueError("LEAP voxel sizes must be positive.")
    if not np.isclose(dx, dy, rtol=1.0e-6, atol=1.0e-9):
        raise LeapProjectorUnavailable(
            "LEAP set_volume uses one in-plane voxelWidth for x and y. "
            f"TomoAnchor provided dx={dx:g}, dy={dy:g}; anisotropic in-plane voxels are not enabled yet."
        )


def _voxel_width(params: GeometryParams) -> float:
    return float(params.voxel_size_mm[2])


def _volume_shape_xyz(params: GeometryParams) -> tuple[int, int, int]:
    nz, ny, nx = (int(value) for value in params.volume_voxels)
    return nx, ny, nz


def _volume_offset_xyz(params: GeometryParams) -> tuple[float, float, float]:
    z_center, y_center, x_center = (float(value) for value in params.origin_offset_mm)
    return x_center, y_center, z_center
