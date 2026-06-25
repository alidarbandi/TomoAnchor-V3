from __future__ import annotations

import atexit
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np

from .geometry_tigre import GeometryParams
from .gpu_projector import DeviceProjectorUnavailable
from .gpu_runtime import require_cupy


_KERNELS: dict[int, tuple[Any, Any]] = {}


_KERNEL_SOURCE = r"""
extern "C" __global__
void matched_voxel_forward(
    const float* x,
    const float* angles,
    const int* indices,
    float* y,
    int nidx,
    int nz,
    int ny,
    int nx,
    int rows,
    int cols,
    float dz,
    float dy,
    float dx,
    float offset_z,
    float offset_y,
    float offset_x,
    float dso,
    float dsd,
    float det_dv,
    float det_du,
    float off_v,
    float off_u,
    float contribution_scale
) {
    long long nvox = (long long)nz * (long long)ny * (long long)nx;
    long long total = (long long)nidx * nvox;
    long long tid = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
    if (tid >= total) {
        return;
    }

    int b = (int)(tid / nvox);
    long long voxel = tid - (long long)b * nvox;
    int ix = (int)(voxel % nx);
    int iy = (int)((voxel / nx) % ny);
    int iz = (int)(voxel / ((long long)nx * (long long)ny));

    float value = x[voxel];
    if (value == 0.0f) {
        return;
    }

    int angle_index = indices[b];
    float theta = angles[angle_index];
    float st = sinf(theta);
    float ct = cosf(theta);
    float odd = dsd - dso;

    float sx = -ct * dso;
    float sy = -st * dso;
    float sz = 0.0f;
    float ux = -st;
    float uy = ct;
    float uz = 0.0f;
    float vx = 0.0f;
    float vy = 0.0f;
    float vz = 1.0f;
    float cx = ct * odd + off_u * ux + off_v * vx;
    float cy = st * odd + off_u * uy + off_v * vy;
    float cz = off_u * uz + off_v * vz;

    float nx_det = cx - sx;
    float ny_det = cy - sy;
    float nz_det = cz - sz;

    float px = dx * ((float)ix - 0.5f * (float)(nx - 1)) + offset_x;
    float py = dy * ((float)iy - 0.5f * (float)(ny - 1)) + offset_y;
    float pz = dz * ((float)iz - 0.5f * (float)(nz - 1)) + offset_z;

    float rx = px - sx;
    float ry = py - sy;
    float rz = pz - sz;
    float denom = rx * nx_det + ry * ny_det + rz * nz_det;
    float numer = nx_det * nx_det + ny_det * ny_det + nz_det * nz_det;
    if (fabsf(denom) < 1.0e-12f) {
        return;
    }
    float t = numer / denom;
    if (!(t > 0.0f) || !isfinite(t)) {
        return;
    }

    float hx = sx + t * rx;
    float hy = sy + t * ry;
    float hz = sz + t * rz;
    float relx = hx - cx;
    float rely = hy - cy;
    float relz = hz - cz;
    float det_u = relx * ux + rely * uy + relz * uz;
    float det_v = relx * vx + rely * vy + relz * vz;
    float col_f = det_u / det_du + 0.5f * (float)(cols - 1);
    float row_f = det_v / det_dv + 0.5f * (float)(rows - 1);

    int c0 = (int)floorf(col_f);
    int r0 = (int)floorf(row_f);
    float fc = col_f - (float)c0;
    float fr = row_f - (float)r0;
    float scaled = value * contribution_scale;

    for (int dr = 0; dr < 2; ++dr) {
        int rr = r0 + dr;
        if (rr < 0 || rr >= rows) {
            continue;
        }
        float wr = dr == 0 ? 1.0f - fr : fr;
        for (int dc = 0; dc < 2; ++dc) {
            int cc = c0 + dc;
            if (cc < 0 || cc >= cols) {
                continue;
            }
            float wc = dc == 0 ? 1.0f - fc : fc;
            float w = wr * wc;
            if (w != 0.0f) {
                atomicAdd(&y[((long long)b * rows + rr) * cols + cc], scaled * w);
            }
        }
    }
}

extern "C" __global__
void matched_voxel_backproject(
    const float* q,
    const float* angles,
    const int* indices,
    float* g,
    int nidx,
    int nz,
    int ny,
    int nx,
    int rows,
    int cols,
    float dz,
    float dy,
    float dx,
    float offset_z,
    float offset_y,
    float offset_x,
    float dso,
    float dsd,
    float det_dv,
    float det_du,
    float off_v,
    float off_u,
    float contribution_scale
) {
    long long nvox = (long long)nz * (long long)ny * (long long)nx;
    long long voxel = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
    if (voxel >= nvox) {
        return;
    }

    int ix = (int)(voxel % nx);
    int iy = (int)((voxel / nx) % ny);
    int iz = (int)(voxel / ((long long)nx * (long long)ny));
    float px = dx * ((float)ix - 0.5f * (float)(nx - 1)) + offset_x;
    float py = dy * ((float)iy - 0.5f * (float)(ny - 1)) + offset_y;
    float pz = dz * ((float)iz - 0.5f * (float)(nz - 1)) + offset_z;

    float acc = 0.0f;
    for (int b = 0; b < nidx; ++b) {
        int angle_index = indices[b];
        float theta = angles[angle_index];
        float st = sinf(theta);
        float ct = cosf(theta);
        float odd = dsd - dso;

        float sx = -ct * dso;
        float sy = -st * dso;
        float sz = 0.0f;
        float ux = -st;
        float uy = ct;
        float uz = 0.0f;
        float vx = 0.0f;
        float vy = 0.0f;
        float vz = 1.0f;
        float cx = ct * odd + off_u * ux + off_v * vx;
        float cy = st * odd + off_u * uy + off_v * vy;
        float cz = off_u * uz + off_v * vz;

        float nx_det = cx - sx;
        float ny_det = cy - sy;
        float nz_det = cz - sz;
        float rx = px - sx;
        float ry = py - sy;
        float rz = pz - sz;
        float denom = rx * nx_det + ry * ny_det + rz * nz_det;
        float numer = nx_det * nx_det + ny_det * ny_det + nz_det * nz_det;
        if (fabsf(denom) < 1.0e-12f) {
            continue;
        }
        float t = numer / denom;
        if (!(t > 0.0f) || !isfinite(t)) {
            continue;
        }

        float hx = sx + t * rx;
        float hy = sy + t * ry;
        float hz = sz + t * rz;
        float relx = hx - cx;
        float rely = hy - cy;
        float relz = hz - cz;
        float det_u = relx * ux + rely * uy + relz * uz;
        float det_v = relx * vx + rely * vy + relz * vz;
        float col_f = det_u / det_du + 0.5f * (float)(cols - 1);
        float row_f = det_v / det_dv + 0.5f * (float)(rows - 1);

        int c0 = (int)floorf(col_f);
        int r0 = (int)floorf(row_f);
        float fc = col_f - (float)c0;
        float fr = row_f - (float)r0;

        for (int dr = 0; dr < 2; ++dr) {
            int rr = r0 + dr;
            if (rr < 0 || rr >= rows) {
                continue;
            }
            float wr = dr == 0 ? 1.0f - fr : fr;
            for (int dc = 0; dc < 2; ++dc) {
                int cc = c0 + dc;
                if (cc < 0 || cc >= cols) {
                    continue;
                }
                float wc = dc == 0 ? 1.0f - fc : fc;
                float w = wr * wc;
                if (w != 0.0f) {
                    acc += q[((long long)b * rows + rr) * cols + cc] * contribution_scale * w;
                }
            }
        }
    }
    g[voxel] += acc;
}
"""


@dataclass(frozen=True)
class MatchedVoxelAdjointTrial:
    lhs: float
    rhs: float
    relative_error: float


@dataclass(frozen=True)
class MatchedVoxelAdjointnessReport:
    backend_name: str
    volume_shape: tuple[int, int, int]
    projection_shape: tuple[int, int, int]
    trials: tuple[MatchedVoxelAdjointTrial, ...]

    @property
    def max_relative_error(self) -> float:
        return max((trial.relative_error for trial in self.trials), default=float("inf"))

    def summary_lines(self) -> list[str]:
        lines = [
            "Matched voxel projector adjointness diagnostic",
            "---------------------------------------------",
            f"Backend: {self.backend_name}",
            f"Volume shape: {self.volume_shape}",
            f"Projection shape: {self.projection_shape}",
        ]
        for index, trial in enumerate(self.trials):
            ratio = trial.rhs / trial.lhs if abs(trial.lhs) > 1.0e-12 else float("nan")
            lines.append(
                f"Trial {index}: lhs={trial.lhs:.8g}, rhs={trial.rhs:.8g}, "
                f"ratio={ratio:.8g}, relative_error={trial.relative_error:.8g}"
            )
        lines.append(f"Max relative error: {self.max_relative_error:.8g}")
        return lines


class MatchedVoxelConeBeamProjectorBackend:
    """Matched discrete cone-beam projector for GPU-resident PDHG.

    The forward operator splats each voxel center into detector pixels with
    bilinear weights. The backprojector gathers from those same detector pixels
    with the same weights, making it the explicit transpose of the implemented
    forward operator.
    """

    projection_layout = "tomo_canonical_angles_rows_cols"
    backend_name = "tomoanchor_matched_voxel_projector"

    def __init__(
        self,
        params: GeometryParams,
        angles_rad: Sequence[float],
        *,
        cp: Any | None = None,
        logger: Callable[[str], None] | None = None,
    ) -> None:
        self.cp = cp or require_cupy()
        self.params = params
        self.angles = np.ascontiguousarray(angles_rad, dtype=np.float32).reshape(-1)
        self.volume_shape = tuple(int(value) for value in params.volume_voxels)
        rows, cols = (int(value) for value in params.detector_pixels)
        self.projection_shape = (int(len(self.angles)), rows, cols)
        self._validate_geometry()
        self.angles_dev = self.cp.asarray(self.angles, dtype=self.cp.float32)
        self._indices_cache: dict[tuple[int, ...], Any] = {}
        self._forward_kernel, self._backproject_kernel = _kernels(self.cp)
        self._threads = 256
        self._log = logger
        if self._log is not None:
            for line in self.diagnostic_report_lines():
                self._log(line)

    def forward_batch(self, x_dev: Any, angle_indices: slice | Sequence[int], out_y_dev: Any) -> None:
        indices = self._normalize_batch(angle_indices)
        self._require_cupy_array(x_dev, self.volume_shape, "x_dev")
        self._require_cupy_array(out_y_dev, (len(indices), self.projection_shape[1], self.projection_shape[2]), "out_y_dev")
        out_y_dev.fill(0)
        nvox = int(np.prod(self.volume_shape))
        total = int(len(indices) * nvox)
        if total == 0:
            return
        blocks = (total + self._threads - 1) // self._threads
        self._forward_kernel((blocks,), (self._threads,), self._kernel_args(x_dev, self._indices_dev(indices), out_y_dev, len(indices)))

    def backproject_batch(
        self,
        q_batch_dev: Any,
        angle_indices: slice | Sequence[int],
        out_g_dev: Any,
        *,
        accumulate: bool = True,
    ) -> None:
        indices = self._normalize_batch(angle_indices)
        self._require_cupy_array(
            q_batch_dev,
            (len(indices), self.projection_shape[1], self.projection_shape[2]),
            "q_batch_dev",
        )
        self._require_cupy_array(out_g_dev, self.volume_shape, "out_g_dev")
        if not accumulate:
            out_g_dev.fill(0)
        nvox = int(np.prod(self.volume_shape))
        if nvox == 0 or len(indices) == 0:
            return
        blocks = (nvox + self._threads - 1) // self._threads
        self._backproject_kernel(
            (blocks,),
            (self._threads,),
            self._kernel_args(q_batch_dev, self._indices_dev(indices), out_g_dev, len(indices)),
        )

    def estimate_memory(self, batch_views: int) -> dict[str, float]:
        nz, ny, nx = self.volume_shape
        rows, cols = self.projection_shape[1:]
        batch_gb = max(1, int(batch_views)) * rows * cols * 4.0 / 1024.0**3
        volume_gb = nz * ny * nx * 4.0 / 1024.0**3
        return {"matched_voxel_batch_gb": batch_gb, "matched_voxel_volume_gb": volume_gb}

    def diagnostic_report_lines(self) -> list[str]:
        rows, cols = self.projection_shape[1:]
        dz, dy, dx = (float(value) for value in self.params.voxel_size_mm)
        d_v, d_u = (float(value) for value in self.params.detector_pixel_size_mm)
        off_v, off_u = self._detector_offsets_mm()
        scale = self._contribution_scale_mm()
        return [
            "TomoAnchor matched voxel projector",
            "----------------------------------",
            f"Projection layout: {self.projection_shape} as (views, rows, cols)",
            f"Volume layout: {self.volume_shape} as (z, y, x)",
            f"Detector: rows={rows}, cols={cols}, pixel=(v={d_v:g}, u={d_u:g}) mm",
            f"Voxel size: dz={dz:g}, dy={dy:g}, dx={dx:g} mm",
            f"Voxel contribution scale: {scale:g} mm",
            f"DSO={float(self.params.source_origin_distance_mm):g} mm, DSD={float(self.params.source_detector_distance_mm):g} mm",
            f"Detector offsets: v={off_v:g} mm, u={off_u:g} mm",
        ]

    def close(self) -> None:
        self._indices_cache.clear()
        self._forward_kernel = None
        self._backproject_kernel = None

    def _kernel_args(self, input_dev: Any, indices_dev: Any, output_dev: Any, nidx: int) -> tuple[Any, ...]:
        nz, ny, nx = self.volume_shape
        rows, cols = self.projection_shape[1:]
        dz, dy, dx = (float(value) for value in self.params.voxel_size_mm)
        offset_z, offset_y, offset_x = (float(value) for value in self.params.origin_offset_mm)
        d_v, d_u = (float(value) for value in self.params.detector_pixel_size_mm)
        off_v, off_u = self._detector_offsets_mm()
        scale = self._contribution_scale_mm()
        return (
            input_dev,
            self.angles_dev,
            indices_dev,
            output_dev,
            np.int32(nidx),
            np.int32(nz),
            np.int32(ny),
            np.int32(nx),
            np.int32(rows),
            np.int32(cols),
            np.float32(dz),
            np.float32(dy),
            np.float32(dx),
            np.float32(offset_z),
            np.float32(offset_y),
            np.float32(offset_x),
            np.float32(float(self.params.source_origin_distance_mm)),
            np.float32(float(self.params.source_detector_distance_mm)),
            np.float32(d_v),
            np.float32(d_u),
            np.float32(off_v),
            np.float32(off_u),
            np.float32(scale),
        )

    def _contribution_scale_mm(self) -> float:
        dz, dy, dx = (float(value) for value in self.params.voxel_size_mm)
        return float((dz + dy + dx) / 3.0)

    def _detector_offsets_mm(self) -> tuple[float, float]:
        d_v, d_u = (float(value) for value in self.params.detector_pixel_size_mm)
        off_v_mm = float(self.params.detector_offset_pixels[0]) * d_v
        off_u_mm = float(self.params.detector_offset_pixels[1]) * d_u
        if self.params.use_center_correction and self.params.center_offset_method == "detector_offset":
            off_u_mm += float(self.params.center_shift_sign) * float(self.params.center_offset_pixels) * d_u
        if self.params.use_center_correction and self.params.center_offset_method == "image_shift":
            raise DeviceProjectorUnavailable(
                "The matched voxel GPU projector currently supports center_offset_method='detector_offset'."
            )
        return off_v_mm, off_u_mm

    def _indices_dev(self, indices: tuple[int, ...]) -> Any:
        cached = self._indices_cache.get(indices)
        if cached is None:
            cached = self.cp.asarray(np.asarray(indices, dtype=np.int32))
            self._indices_cache[indices] = cached
        return cached

    def _normalize_batch(self, angle_indices: slice | Sequence[int]) -> tuple[int, ...]:
        if isinstance(angle_indices, slice):
            start = 0 if angle_indices.start is None else int(angle_indices.start)
            stop = len(self.angles) if angle_indices.stop is None else int(angle_indices.stop)
            step = 1 if angle_indices.step is None else int(angle_indices.step)
            indices = tuple(range(start, stop, step))
        else:
            indices = tuple(int(index) for index in angle_indices)
        for index in indices:
            if index < 0 or index >= len(self.angles):
                raise IndexError(f"Angle index {index} is outside valid range [0, {len(self.angles)}).")
        return indices

    def _require_cupy_array(self, array: Any, shape: tuple[int, ...], name: str) -> None:
        if not isinstance(array, self.cp.ndarray):
            raise DeviceProjectorUnavailable(f"{name} must be a CuPy device array.")
        if tuple(int(value) for value in array.shape) != tuple(int(value) for value in shape):
            raise ValueError(f"{name} has shape {tuple(array.shape)}, expected {shape}.")
        if array.dtype != self.cp.float32:
            raise TypeError(f"{name} must be float32, got {array.dtype}.")
        if not bool(array.flags.c_contiguous):
            raise ValueError(f"{name} must be C-contiguous.")

    def _validate_geometry(self) -> None:
        if len(self.angles) == 0:
            raise ValueError("Matched voxel projector requires at least one angle.")
        if any(int(value) <= 0 for value in self.volume_shape):
            raise ValueError(f"Volume shape must be positive, got {self.volume_shape}.")
        if any(int(value) <= 0 for value in self.projection_shape[1:]):
            raise ValueError(f"Detector shape must be positive, got {self.projection_shape[1:]}.")
        if any(float(value) <= 0.0 for value in self.params.voxel_size_mm):
            raise ValueError("Voxel sizes must be positive.")
        if any(float(value) <= 0.0 for value in self.params.detector_pixel_size_mm):
            raise ValueError("Detector pixel sizes must be positive.")
        if float(self.params.source_origin_distance_mm) <= 0.0:
            raise ValueError("Source-origin distance must be positive.")
        if float(self.params.source_detector_distance_mm) <= 0.0:
            raise ValueError("Source-detector distance must be positive.")


def run_matched_voxel_adjointness(
    backend: MatchedVoxelConeBeamProjectorBackend,
    *,
    trials: int = 3,
    seed: int = 1234,
) -> MatchedVoxelAdjointnessReport:
    cp = backend.cp
    rng = np.random.default_rng(seed)
    trial_results: list[MatchedVoxelAdjointTrial] = []
    for _index in range(max(1, int(trials))):
        x_dev = cp.asarray(rng.standard_normal(backend.volume_shape).astype(np.float32))
        y_dev = cp.asarray(rng.standard_normal(backend.projection_shape).astype(np.float32))
        ax_dev = cp.zeros(backend.projection_shape, dtype=cp.float32)
        aty_dev = cp.zeros(backend.volume_shape, dtype=cp.float32)
        backend.forward_batch(x_dev, slice(0, backend.projection_shape[0]), ax_dev)
        backend.backproject_batch(y_dev, slice(0, backend.projection_shape[0]), aty_dev, accumulate=False)
        lhs = float(cp.sum(ax_dev * y_dev, dtype=cp.float32).get())
        rhs = float(cp.sum(x_dev * aty_dev, dtype=cp.float32).get())
        rel = abs(lhs - rhs) / max(abs(lhs), abs(rhs), 1.0)
        trial_results.append(MatchedVoxelAdjointTrial(lhs=lhs, rhs=rhs, relative_error=float(rel)))
    return MatchedVoxelAdjointnessReport(
        backend_name=backend.backend_name,
        volume_shape=backend.volume_shape,
        projection_shape=backend.projection_shape,
        trials=tuple(trial_results),
    )


def _kernels(cp: Any) -> tuple[Any, Any]:
    key = id(cp)
    cached = _KERNELS.get(key)
    if cached is None:
        cached = (
            cp.RawKernel(_KERNEL_SOURCE, "matched_voxel_forward"),
            cp.RawKernel(_KERNEL_SOURCE, "matched_voxel_backproject"),
        )
        _KERNELS[key] = cached
    return cached


def _clear_kernel_cache() -> None:
    try:
        _KERNELS.clear()
    except Exception:
        pass


atexit.register(_clear_kernel_cache)
