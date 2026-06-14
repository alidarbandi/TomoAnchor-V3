from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Any, Callable

import numpy as np

from .admm_tv_mbir import ADMMIterationMetrics, ADMMResult
from .cancel_utils import raise_if_cancelled
from .config import GPUResidentPDHGConfig, MBIRConfig
from .gpu_collectives import all_reduce_sum_inplace
from .gpu_pdhg_memory import GPUResidentPDHGMemoryPlan, plan_gpu_pdhg_memory
from .gpu_projector import GPUProjectorBackend, batch_length, iter_contiguous_angle_batches
from .gpu_runtime import GPUResidentRuntimeError, create_gpu_runtime
from .gpu_tv_kernels import (
    add_gradient_laplacian_inplace,
    add_tv_adjoint_inplace,
    primal_update_inplace,
    tv_norm_isotropic_gpu,
    update_tv_dual_inplace,
)


@dataclass(frozen=True)
class GPUResidentStepSizes:
    tau: float
    sigma: float
    operator_norm: float


class GPUResidentPDHGReconstructor:
    """Exact full-data projection-batched GPU-resident PDHG solver."""

    def __init__(
        self,
        projector: GPUProjectorBackend,
        config: GPUResidentPDHGConfig | None = None,
        *,
        mbir_config: MBIRConfig | None = None,
        logger: Callable[[str], None] | None = None,
        progress_callback: Callable[[ADMMIterationMetrics, Any | None], None] | None = None,
        preview_request_callback: Callable[[], object] | None = None,
        cancel_check: Callable[[], bool] | None = None,
        runtime: Any | None = None,
    ) -> None:
        self.projector = projector
        self.config = config or GPUResidentPDHGConfig()
        self.mbir_config = mbir_config
        self.logger = logger
        self.progress_callback = progress_callback
        self.preview_request_callback = preview_request_callback
        self.cancel_check = cancel_check
        self.runtime = runtime
        self.memory_plan: GPUResidentPDHGMemoryPlan | None = None

    def reconstruct(self, b, x0=None) -> ADMMResult:
        cfg = self.config
        if not cfg.exact_full_data:
            raise GPUResidentRuntimeError("pdhg_gpu_resident currently requires exact_full_data=true.")
        if cfg.ordered_subset_mode:
            raise GPUResidentRuntimeError(
                "ordered_subset_mode is approximate and is not implemented under the exact pdhg_gpu_resident solver."
            )
        runtime = self.runtime or create_gpu_runtime(
            cfg.gpus,
            min_free_vram_gb=float(cfg.min_free_vram_gb),
        )
        self.runtime = runtime
        cp = runtime.cp
        if runtime.uses_multiple_gpus:
            all_reduce_sum_inplace([cp.empty((1,), dtype=cp.float32) for _ in runtime.devices], nccl_enabled=cfg.nccl_enabled)

        with runtime.primary_device:
            b_dev = cp.asarray(b, dtype=_cp_dtype(cp, cfg.projection_dtype))
            if tuple(int(value) for value in b_dev.shape) != tuple(int(value) for value in self.projector.projection_shape):
                raise ValueError(
                    f"Projection data shape {tuple(b_dev.shape)} does not match projector shape {self.projector.projection_shape}."
                )
            x_shape = tuple(int(value) for value in self.projector.volume_shape)
            if x0 is None:
                x_dev = cp.zeros(x_shape, dtype=_cp_dtype(cp, cfg.primal_dtype))
            else:
                x_dev = cp.asarray(x0, dtype=_cp_dtype(cp, cfg.primal_dtype))
            if x_dev.shape != x_shape:
                raise ValueError(f"Initial volume shape {tuple(x_dev.shape)} does not match projector shape {x_shape}.")
            positivity = self._positivity()
            if positivity:
                cp.maximum(x_dev, 0.0, out=x_dev)
            x_bar_dev = x_dev.copy()
            x_old_dev = cp.empty_like(x_dev)
            g_dev = cp.empty_like(x_dev)
            q_dev = cp.zeros(self.projector.projection_shape, dtype=_cp_dtype(cp, cfg.data_dual_dtype))
            tv_dtype = _cp_dtype(cp, cfg.tv_dual_dtype)
            px_dev = cp.zeros(x_shape, dtype=tv_dtype)
            py_dev = cp.zeros(x_shape, dtype=tv_dtype)
            pz_dev = cp.zeros(x_shape, dtype=tv_dtype)

            self.memory_plan = plan_gpu_pdhg_memory(
                x_shape,
                self.projector.projection_shape,
                cfg,
                gpu_count=len(runtime.gpu_ids),
                min_free_vram_gb=min((info.free_gb for info in runtime.device_infos), default=None),
            )
            batch_views = self.memory_plan.batch_views
            y_buffer = cp.empty(
                (batch_views, self.projector.projection_shape[1], self.projector.projection_shape[2]),
                dtype=_cp_dtype(cp, cfg.projection_dtype),
            )
            self._log("Starting GPU-resident exact PDHG reconstruction.")
            self._log(f"Projection batch views: {batch_views}; TV dual dtype: {self.memory_plan.tv_dual_dtype}.")
            steps = self._estimate_step_sizes(x_shape, batch_views, cp)
            self._log(
                f"GPU-resident PDHG step sizes: tau={steps.tau:.6g}, sigma={steps.sigma:.6g}, "
                f"estimated ||[A;G]||={steps.operator_norm:.6g}"
            )

            started = perf_counter()
            metrics: list[ADMMIterationMetrics] = []
            converged = False
            message = "maximum iterations reached"
            max_iterations = int(cfg.max_iterations or self._mbir_max_iterations())
            metrics_every = max(1, int(cfg.metrics_every))
            preview_every = max(1, int(cfg.preview_every))

            for iteration in range(1, max_iterations + 1):
                raise_if_cancelled(self.cancel_check, "GPU-resident PDHG reconstruction cancelled.")
                g_dev.fill(0)
                for batch in iter_contiguous_angle_batches(self.projector.projection_shape[0], batch_views):
                    current = batch_length(batch)
                    y_batch = y_buffer[:current]
                    self.projector.forward_batch(x_bar_dev, batch, y_batch)
                    q_batch = q_dev[batch]
                    q_batch += steps.sigma * (y_batch - b_dev[batch])
                    q_batch /= 1.0 + steps.sigma
                    self.projector.backproject_batch(q_batch, batch, g_dev, accumulate=True)

                update_tv_dual_inplace(
                    x_bar_dev,
                    px_dev,
                    py_dev,
                    pz_dev,
                    sigma=steps.sigma,
                    radius=self._lambda_tv(),
                )
                add_tv_adjoint_inplace(g_dev, px_dev, py_dev, pz_dev)
                relative_change = primal_update_inplace(
                    x_dev,
                    x_bar_dev,
                    x_old_dev,
                    g_dev,
                    tau=steps.tau,
                    theta=float(cfg.theta),
                    positivity=positivity,
                )
                metric_due = iteration == 1 or iteration % metrics_every == 0 or iteration == max_iterations
                preview_due = iteration == 1 or iteration % preview_every == 0 or iteration == max_iterations
                if metric_due or preview_due:
                    metric = self._evaluate_metrics(
                        iteration,
                        b_dev,
                        x_dev,
                        y_buffer,
                        batch_views,
                        relative_change,
                        perf_counter() - started,
                    )
                    metrics.append(metric)
                    self._log(
                        f"GPU PDHG {iteration:03d}: obj={metric.objective:.6g}, "
                        f"data={metric.data_fidelity:.6g}, tv={metric.tv_term:.6g}, "
                        f"rel_dx={metric.relative_x_change:.3g}"
                    )
                    if self.progress_callback is not None:
                        preview_payload = self._preview_slice_payload(x_dev, cp) if preview_due else None
                        self.progress_callback(metric, preview_payload)
                if iteration > 1 and relative_change <= self._relative_tolerance():
                    converged = True
                    message = "converged"
                    break

            runtime.synchronize()
            return ADMMResult(cp.asnumpy(x_dev).astype(np.float32, copy=False), metrics, converged, message)

    def _estimate_step_sizes(self, shape: tuple[int, int, int], batch_views: int, cp) -> GPUResidentStepSizes:
        iterations = max(1, int(self.config.power_iterations))
        rng = cp.random.default_rng(17)
        x_dev = rng.standard_normal(shape, dtype=cp.float32)
        x_dev /= cp.maximum(cp.linalg.norm(x_dev.ravel()), cp.float32(1.0e-12))
        y_dev = cp.empty_like(x_dev)
        tv_scratch = tuple(cp.zeros(shape, dtype=cp.float32) for _ in range(3))
        y_buffer = cp.empty(
            (batch_views, self.projector.projection_shape[1], self.projector.projection_shape[2]),
            dtype=_cp_dtype(cp, self.config.projection_dtype),
        )
        norm_estimate = cp.float32(1.0)
        for iteration in range(1, iterations + 1):
            raise_if_cancelled(self.cancel_check, "GPU-resident PDHG step-size estimation cancelled.")
            self._log(f"Estimating GPU-resident PDHG operator norm: power iteration {iteration}/{iterations}.")
            y_dev.fill(0)
            for batch in iter_contiguous_angle_batches(self.projector.projection_shape[0], batch_views):
                current = batch_length(batch)
                y_batch = y_buffer[:current]
                self.projector.forward_batch(x_dev, batch, y_batch)
                self.projector.backproject_batch(y_batch, batch, y_dev, accumulate=True)
            add_gradient_laplacian_inplace(y_dev, x_dev, tv_scratch)
            norm_estimate = cp.maximum(cp.linalg.norm(y_dev.ravel()), cp.float32(1.0e-12))
            x_dev[...] = y_dev / norm_estimate
        operator_norm = float(cp.sqrt(norm_estimate).get())
        if self.config.tau is not None and self.config.sigma is not None:
            return GPUResidentStepSizes(float(self.config.tau), float(self.config.sigma), operator_norm)
        step = float(self.config.step_safety) / max(operator_norm, 1.0e-12)
        tau = float(self.config.tau) if self.config.tau is not None else step
        sigma = float(self.config.sigma) if self.config.sigma is not None else step
        return GPUResidentStepSizes(tau=tau, sigma=sigma, operator_norm=operator_norm)

    def _evaluate_metrics(
        self,
        iteration: int,
        b_dev,
        x_dev,
        y_buffer,
        batch_views: int,
        relative_change: float,
        elapsed_s: float,
    ) -> ADMMIterationMetrics:
        cp = self.runtime.cp if self.runtime is not None else require_runtime_cupy()
        residual_sum = cp.zeros((1,), dtype=cp.float32)
        for batch in iter_contiguous_angle_batches(self.projector.projection_shape[0], batch_views):
            current = batch_length(batch)
            y_batch = y_buffer[:current]
            self.projector.forward_batch(x_dev, batch, y_batch)
            residual = y_batch - b_dev[batch]
            residual_sum[0] += cp.sum(residual * residual, dtype=cp.float32)
        data = 0.5 * float(residual_sum[0].get())
        tv = self._lambda_tv() * tv_norm_isotropic_gpu(x_dev, epsilon=self._tv_epsilon())
        return ADMMIterationMetrics(
            iteration=int(iteration),
            objective=float(data + tv),
            data_fidelity=float(data),
            tv_term=float(tv),
            primal_residual=float("nan"),
            dual_residual=float("nan"),
            relative_x_change=float(relative_change),
            cg_residual=float("nan"),
            cg_iterations=0,
            elapsed_s=float(elapsed_s),
            solver="pdhg_gpu_resident",
        )

    def _preview_slice_payload(self, x_dev, cp) -> dict[str, object]:
        request = self.preview_request_callback() if callable(self.preview_request_callback) else None
        request_map = request if isinstance(request, dict) else {}
        shape = tuple(int(value) for value in x_dev.shape)
        slice_counts = {
            "Axial": max(1, shape[0]),
            "Coronal": max(1, shape[1]),
            "Sagittal": max(1, shape[2]),
        }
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
            image_dev = x_dev[:, slice_index, :]
        elif view == "Sagittal":
            image_dev = x_dev[:, :, slice_index]
        else:
            image_dev = x_dev[slice_index]
        image = cp.asnumpy(cp.ascontiguousarray(image_dev)).astype(np.float32, copy=False)
        return {
            "preview_image": np.ascontiguousarray(image, dtype=np.float32),
            "preview_view": view,
            "preview_slice_index": slice_index,
            "preview_slice_counts": slice_counts,
        }

    def _lambda_tv(self) -> float:
        if self.config.lambda_tv is not None:
            return float(self.config.lambda_tv)
        if self.mbir_config is not None:
            return float(self.mbir_config.lambda_tv)
        return 1.0e-3

    def _tv_epsilon(self) -> float:
        if self.config.tv_epsilon is not None:
            return float(self.config.tv_epsilon)
        if self.mbir_config is not None:
            return float(self.mbir_config.tv_epsilon)
        return 1.0e-8

    def _positivity(self) -> bool:
        if self.config.positivity is not None:
            return bool(self.config.positivity)
        if self.mbir_config is not None:
            return bool(self.mbir_config.positivity)
        return True

    def _relative_tolerance(self) -> float:
        if self.mbir_config is not None:
            return float(self.mbir_config.tolerance_relative_change)
        return 1.0e-5

    def _mbir_max_iterations(self) -> int:
        if self.mbir_config is not None:
            return int(self.mbir_config.max_admm_iterations)
        return int(self.config.max_iterations)

    def _log(self, message: str) -> None:
        if self.logger is not None:
            self.logger(message)


def require_runtime_cupy():
    from .gpu_runtime import require_cupy

    return require_cupy()


def _cp_dtype(cp, value: str):
    normalized = str(value or "float32").strip().lower()
    if normalized in {"float16", "half", "fp16"}:
        return cp.float16
    return cp.float32
