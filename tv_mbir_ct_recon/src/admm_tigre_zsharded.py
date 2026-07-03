from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Any, Callable

import numpy as np

from .admm_tv_mbir import ADMMIterationMetrics, ADMMResult
from .cancel_utils import raise_if_cancelled
from .config import MBIRConfig
from .gmres_sharded import GMRESResult, gmres_sharded
from .sharded_array import ShardedVolume
from .tigre_zsharded_operator import ZShardedTigreOperator
from .tv_sharded import (
    gradient_adjoint_sharded,
    gradient_sharded,
    isotropic_shrinkage_sharded,
    tv_norm_sharded,
)


@dataclass(frozen=True)
class V3SolverScalars:
    lambda_tv: float
    rho: float
    tv_epsilon: float
    positivity: bool
    max_admm_iterations: int
    gmres_restart: int
    gmres_max_iterations: int
    gmres_tolerance: float
    gmres_reorthogonalize: bool
    checkpoint_every: int
    preview_every: int
    metrics_every: int


class ZShardedTigreADMMGMRESReconstructor:
    def __init__(
        self,
        operator: ZShardedTigreOperator,
        config: Any,
        *,
        mbir_config: MBIRConfig | None = None,
        logger: Callable[[str], None] | None = None,
        progress_callback: Callable[[object, object | None], None] | None = None,
        preview_request_callback: Callable[[], object] | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> None:
        self.operator = operator
        self.config = config
        self.mbir_config = mbir_config or MBIRConfig()
        self.logger = logger
        self.progress_callback = progress_callback
        self.preview_request_callback = preview_request_callback
        self.cancel_check = cancel_check

    def reconstruct(
        self,
        b: np.ndarray,
        x0: np.ndarray | None = None,
        projection_weights: np.ndarray | None = None,
    ) -> ADMMResult:
        cfg = self._scalars()
        projections = self.operator.prepare_projection_data(b)
        if projections.shape != self.operator.projection_shape:
            raise ValueError(f"Projection stack shape {projections.shape} does not match {self.operator.projection_shape}.")
        if cfg.rho <= 0.0:
            raise ValueError("V3 ADMM rho must be positive.")
        if cfg.lambda_tv < 0.0:
            raise ValueError("V3 lambda_tv must be non-negative.")

        started = perf_counter()
        self._log("Starting TomoAnchor V3 TIGRE z-sharded ADMM-GMRES reconstruction.")
        self._log(
            f"lambda_tv={cfg.lambda_tv:g}, rho={cfg.rho:g}, ADMM iterations={cfg.max_admm_iterations}, "
            f"GMRES restart={cfg.gmres_restart}, GMRES max_iterations={cfg.gmres_max_iterations}"
        )
        self._log("Precomputing global sharded RHS B W^2 b.")
        rhs_data = self.operator.precompute_btb_rhs(projections, projection_weights)
        if x0 is None:
            x = self.operator.zeros_sharded_volume()
        else:
            x = self.operator.sharded_from_numpy(np.asarray(x0, dtype=np.float32))
        if cfg.positivity:
            _project_positive(x)

        gx, gy, gz = gradient_sharded(x)
        d = (gx.zeros_like(), gy.zeros_like(), gz.zeros_like())
        u = (gx.zeros_like(), gy.zeros_like(), gz.zeros_like())
        metrics: list[ADMMIterationMetrics] = []
        converged = False
        message = "maximum iterations reached"

        for iteration in range(1, cfg.max_admm_iterations + 1):
            raise_if_cancelled(self.cancel_check, "V3 ADMM-GMRES reconstruction cancelled.")
            self._log(f"Starting V3 ADMM iteration {iteration}/{cfg.max_admm_iterations}.")
            x_previous = x.copy()
            d_previous = tuple(item.copy() for item in d)
            tv_rhs_input = (
                d[0].subtract(u[0]),
                d[1].subtract(u[1]),
                d[2].subtract(u[2]),
            )
            rhs = rhs_data.copy()
            rhs.axpy(cfg.rho, gradient_adjoint_sharded(*tv_rhs_input))

            def matvec(v: ShardedVolume) -> ShardedVolume:
                data = self.operator.normal(v, projection_weights)
                tv = gradient_adjoint_sharded(*gradient_sharded(v))
                data.axpy(cfg.rho, tv)
                return data

            def gmres_callback(inner_iteration: int, relative_residual: float, absolute_residual: float) -> None:
                self._log(
                    f"V3 ADMM {iteration:03d} GMRES {inner_iteration}/{cfg.gmres_max_iterations}: "
                    f"relative_residual={relative_residual:.3e}"
                )
                if self.progress_callback is not None:
                    self.progress_callback(
                        {
                            "kind": "gmres_progress",
                            "solver": "tigre_zsharded_admm_gmres",
                            "admm_iteration": int(iteration),
                            "max_admm_iterations": int(cfg.max_admm_iterations),
                            "gmres_iteration": int(inner_iteration),
                            "gmres_max_iterations": int(cfg.gmres_max_iterations),
                            "gmres_relative_residual": float(relative_residual),
                            "gmres_absolute_residual": float(absolute_residual),
                            "elapsed_s": float(perf_counter() - started),
                        },
                        None,
                    )

            gmres_result: GMRESResult = gmres_sharded(
                matvec,
                rhs,
                x0=x,
                restart=cfg.gmres_restart,
                max_iterations=cfg.gmres_max_iterations,
                tolerance=cfg.gmres_tolerance,
                reorthogonalize=cfg.gmres_reorthogonalize,
                callback=gmres_callback,
                cancel_check=self.cancel_check,
            )
            x = gmres_result.x
            if cfg.positivity:
                _project_positive(x)
            gx, gy, gz = gradient_sharded(x)
            z = (gx.add(u[0]), gy.add(u[1]), gz.add(u[2]))
            d = isotropic_shrinkage_sharded(z[0], z[1], z[2], cfg.lambda_tv / cfg.rho)
            u[0].axpy(1.0, gx)
            u[0].axpy(-1.0, d[0])
            u[1].axpy(1.0, gy)
            u[1].axpy(-1.0, d[1])
            u[2].axpy(1.0, gz)
            u[2].axpy(-1.0, d[2])

            metric = self._evaluate_metrics(
                iteration,
                projections,
                projection_weights,
                x,
                x_previous,
                d,
                d_previous,
                gmres_result,
                cfg,
                perf_counter() - started,
            )
            metrics.append(metric)
            self._log(
                f"V3 ADMM {iteration:03d}: obj={metric.objective:.6g}, data={metric.data_fidelity:.6g}, "
                f"tv={metric.tv_term:.6g}, r={metric.primal_residual:.3g}, s={metric.dual_residual:.3g}, "
                f"rel_dx={metric.relative_x_change:.3g}, gmres={metric.gmres_relative_residual:.3g}"
            )
            if self.progress_callback is not None:
                metrics_due = _due(iteration, cfg.metrics_every)
                preview_due = _due(iteration, cfg.preview_every)
                checkpoint_due = _due(iteration, cfg.checkpoint_every)
                if metrics_due or preview_due or checkpoint_due:
                    payload = self._preview_payload(x) if preview_due else {}
                    payload["metrics_due"] = bool(metrics_due)
                    payload["preview_due"] = bool(preview_due)
                    payload["checkpoint_due"] = bool(checkpoint_due)
                    if checkpoint_due:
                        payload["checkpoint_volume"] = x.concat_to_numpy()
                    self.progress_callback(metric, payload)
            if (
                metric.primal_residual <= float(self.mbir_config.tolerance_primal)
                and metric.dual_residual <= float(self.mbir_config.tolerance_dual)
                and metric.relative_x_change <= float(self.mbir_config.tolerance_relative_change)
                and metric.gmres_relative_residual <= cfg.gmres_tolerance
            ):
                converged = True
                message = "converged"
                break

        return ADMMResult(x.concat_to_numpy(), metrics, converged, message)

    def _evaluate_metrics(
        self,
        iteration: int,
        b: np.ndarray,
        projection_weights: np.ndarray | None,
        x: ShardedVolume,
        x_previous: ShardedVolume,
        d: tuple[ShardedVolume, ShardedVolume, ShardedVolume],
        d_previous: tuple[ShardedVolume, ShardedVolume, ShardedVolume],
        gmres_result: GMRESResult,
        cfg: V3SolverScalars,
        elapsed_s: float,
    ) -> ADMMIterationMetrics:
        data = 0.5 * self.operator.data_residual_squared(x, b, projection_weights)
        tv = cfg.lambda_tv * tv_norm_sharded(x, cfg.tv_epsilon)
        gx, gy, gz = gradient_sharded(x)
        primal = (
            gx.subtract(d[0]).dot(gx.subtract(d[0]))
            + gy.subtract(d[1]).dot(gy.subtract(d[1]))
            + gz.subtract(d[2]).dot(gz.subtract(d[2]))
        ) ** 0.5
        dual_input = (
            d[0].subtract(d_previous[0]),
            d[1].subtract(d_previous[1]),
            d[2].subtract(d_previous[2]),
        )
        dual = cfg.rho * gradient_adjoint_sharded(*dual_input).norm()
        rel_dx = x.subtract(x_previous).norm() / max(x_previous.norm(), 1.0e-12)
        timing = getattr(self.operator, "timing", None)
        plan = getattr(self.operator, "hybrid_plan", None)
        h2d_volume_gib = float(getattr(timing, "h2d_volume_gib", 0.0))
        d2h_volume_gib = float(getattr(timing, "d2h_volume_gib", 0.0))
        h2d_projection_gib = float(getattr(timing, "h2d_projection_gib", 0.0))
        d2h_projection_gib = float(getattr(timing, "d2h_projection_gib", 0.0))
        return ADMMIterationMetrics(
            iteration=int(iteration),
            objective=float(data + tv),
            data_fidelity=float(data),
            tv_term=float(tv),
            primal_residual=float(primal),
            dual_residual=float(dual),
            relative_x_change=float(rel_dx),
            cg_residual=float("nan"),
            cg_iterations=0,
            elapsed_s=float(elapsed_s),
            solver="tigre_zsharded_admm_gmres",
            gmres_relative_residual=float(gmres_result.relative_residual),
            gmres_iterations=int(gmres_result.iterations),
            gmres_restart=int(cfg.gmres_restart),
            projection_batches=len(self.operator.iter_angle_batches()),
            shard_count=len(self.operator.volume_shards),
            gpu_count=max(1, len(self.operator.gpu_ids)),
            residency_mode=str(self.operator.residency_mode),
            execution_strategy=str(getattr(plan, "execution_strategy", "")),
            projection_residency=str(getattr(plan, "projection_residency", "")),
            vector_cache_policy=str(getattr(plan, "vector_cache_policy", "")),
            projection_batch_size=int(getattr(self.operator, "projection_batch_size", 0)),
            projection_window_views=int(getattr(plan, "projection_window_views", 0) or 0),
            shard_group_slices=int(getattr(plan, "shard_group_slices", 0) or 0),
            shard_group_count=int(getattr(plan, "shard_group_count", 0) or 0),
            full_current_vector_cached=bool(getattr(plan, "full_current_vector_cached", False)),
            operator_forward_calls=int(getattr(timing, "forward_calls", 0)),
            operator_backproject_calls=int(getattr(timing, "backproject_calls", 0)),
            operator_forward_seconds=float(getattr(timing, "forward_seconds", 0.0)),
            operator_backproject_seconds=float(getattr(timing, "backproject_seconds", 0.0)),
            h2d_volume_gib=h2d_volume_gib,
            d2h_volume_gib=d2h_volume_gib,
            h2d_projection_gib=h2d_projection_gib,
            d2h_projection_gib=d2h_projection_gib,
            h2d_total_gib=h2d_volume_gib + h2d_projection_gib,
            d2h_total_gib=d2h_volume_gib + d2h_projection_gib,
            device_cache_hits=int(getattr(timing, "device_cache_hits", 0)),
            device_cache_misses=int(getattr(timing, "device_cache_misses", 0)),
            buffer_reuses=int(getattr(timing, "buffer_reuses", 0)),
            buffer_allocations=int(getattr(timing, "buffer_allocations", 0)),
            pool_trims=int(getattr(timing, "pool_trims", 0)),
        )

    def _preview_payload(self, x: ShardedVolume) -> dict[str, object]:
        request = self.preview_request_callback() if callable(self.preview_request_callback) else None
        request_map = request if isinstance(request, dict) else {}
        shape = x.global_shape
        counts = {"Axial": shape[0], "Coronal": shape[1], "Sagittal": shape[2]}
        view_text = str(request_map.get("view") or "Axial").strip().lower()
        if view_text.startswith("cor"):
            view = "Coronal"
        elif view_text.startswith("sag"):
            view = "Sagittal"
        else:
            view = "Axial"
        index = int(request_map.get("slice_index", max(0, counts[view] // 2)))
        index = min(max(index, 0), counts[view] - 1)
        image = x.slice_to_numpy(view, index)
        return {
            "preview_image": np.ascontiguousarray(image, dtype=np.float32),
            "preview_view": view,
            "preview_slice_index": index,
            "preview_slice_counts": counts,
        }

    def _scalars(self) -> V3SolverScalars:
        cfg = self.config
        mbir = self.mbir_config
        return V3SolverScalars(
            lambda_tv=float(cfg.lambda_tv if cfg.lambda_tv is not None else mbir.lambda_tv),
            rho=float(cfg.rho if cfg.rho is not None else mbir.rho),
            tv_epsilon=float(cfg.tv_epsilon if cfg.tv_epsilon is not None else mbir.tv_epsilon),
            positivity=bool(cfg.positivity if cfg.positivity is not None else mbir.positivity),
            max_admm_iterations=int(cfg.max_admm_iterations if cfg.max_admm_iterations is not None else mbir.max_admm_iterations),
            gmres_restart=int(cfg.gmres_restart),
            gmres_max_iterations=int(cfg.gmres_max_iterations),
            gmres_tolerance=float(cfg.gmres_tolerance),
            gmres_reorthogonalize=bool(cfg.gmres_reorthogonalize),
            checkpoint_every=max(1, int(cfg.checkpoint_every)),
            preview_every=max(1, int(cfg.preview_every)),
            metrics_every=max(1, int(cfg.metrics_every)),
        )

    def _log(self, message: str) -> None:
        if self.logger is not None:
            self.logger(message)


def _project_positive(x: ShardedVolume) -> None:
    xp = x.xp
    for array in x.shards:
        xp.maximum(array, 0.0, out=array)


def _due(iteration: int, every: int) -> bool:
    return int(iteration) == 1 or int(iteration) % max(1, int(every)) == 0
