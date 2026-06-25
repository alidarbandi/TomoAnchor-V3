from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from .cancel_utils import raise_if_cancelled
from .sharded_array import ShardedVolume, linear_combination


@dataclass
class GMRESResult:
    x: ShardedVolume
    iterations: int
    relative_residual: float
    absolute_residual: float
    converged: bool
    message: str


def gmres_sharded(
    matvec: Callable[[ShardedVolume], ShardedVolume],
    rhs: ShardedVolume,
    *,
    x0: ShardedVolume | None = None,
    restart: int = 12,
    max_iterations: int = 30,
    tolerance: float = 1.0e-4,
    absolute_tolerance: float = 0.0,
    reorthogonalize: bool = True,
    preconditioner: Callable[[ShardedVolume], ShardedVolume] | None = None,
    callback: Callable[[int, float, float], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> GMRESResult:
    restart = max(1, int(restart))
    max_iterations = max(1, int(max_iterations))
    tolerance = max(0.0, float(tolerance))
    absolute_tolerance = max(0.0, float(absolute_tolerance))
    x = x0.copy() if x0 is not None else rhs.zeros_like()
    rhs_norm = max(rhs.norm(), 1.0e-30)
    total_iterations = 0

    while total_iterations < max_iterations:
        raise_if_cancelled(cancel_check, "GMRES solve cancelled.")
        residual = rhs.subtract(matvec(x))
        if preconditioner is not None:
            residual = preconditioner(residual)
        beta = residual.norm()
        relative = beta / rhs_norm
        if beta <= absolute_tolerance or relative <= tolerance:
            return GMRESResult(x, total_iterations, float(relative), float(beta), True, "converged")

        q: list[ShardedVolume] = []
        q0 = residual.copy()
        q0.scale(1.0 / max(beta, 1.0e-30))
        q.append(q0)
        h = np.zeros((restart + 1, restart), dtype=np.float64)
        inner_count = min(restart, max_iterations - total_iterations)
        last_relative = relative
        last_absolute = beta
        y_solution = np.zeros((0,), dtype=np.float64)

        for j in range(inner_count):
            raise_if_cancelled(cancel_check, "GMRES solve cancelled.")
            v = matvec(q[j])
            if preconditioner is not None:
                v = preconditioner(v)
            for i in range(j + 1):
                h[i, j] = q[i].dot(v)
                v.axpy(-h[i, j], q[i])
            if reorthogonalize:
                for i in range(j + 1):
                    correction = q[i].dot(v)
                    h[i, j] += correction
                    v.axpy(-correction, q[i])
            h[j + 1, j] = v.norm()
            if h[j + 1, j] > 1.0e-30:
                v.scale(1.0 / h[j + 1, j])
                q.append(v)

            e1 = np.zeros((j + 2,), dtype=np.float64)
            e1[0] = beta
            y_solution, *_ = np.linalg.lstsq(h[: j + 2, : j + 1], e1, rcond=None)
            residual_estimate = float(np.linalg.norm(e1 - h[: j + 2, : j + 1] @ y_solution))
            last_absolute = residual_estimate
            last_relative = residual_estimate / rhs_norm
            total_iterations += 1
            if callback is not None:
                callback(total_iterations, float(last_relative), float(last_absolute))
            if residual_estimate <= absolute_tolerance or last_relative <= tolerance:
                x = _apply_krylov_update(x, q, y_solution)
                return GMRESResult(x, total_iterations, float(last_relative), float(last_absolute), True, "converged")
            if h[j + 1, j] <= 1.0e-30:
                break

        if y_solution.size:
            x = _apply_krylov_update(x, q, y_solution)
        else:
            return GMRESResult(x, total_iterations, float(last_relative), float(last_absolute), False, "stagnated")

    residual = rhs.subtract(matvec(x))
    absolute = residual.norm()
    relative = absolute / rhs_norm
    return GMRESResult(x, total_iterations, float(relative), float(absolute), False, "maximum iterations reached")


def _apply_krylov_update(x: ShardedVolume, q: list[ShardedVolume], y: np.ndarray) -> ShardedVolume:
    update = linear_combination([(float(coeff), q[index]) for index, coeff in enumerate(y)], template=x)
    out = x.copy()
    out.axpy(1.0, update)
    return out
