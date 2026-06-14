from __future__ import annotations

import numpy as np

from src.config import MBIRConfig
from src.pdhg_tv_mbir import PDHGTVMBIRReconstructor


class IdentityOperator:
    def __init__(self, shape: tuple[int, int, int]) -> None:
        self.volume_shape = shape
        self.projection_shape = shape

    def forward(self, x):
        return np.asarray(x, dtype=np.float32)

    def backproject(self, y):
        return np.asarray(y, dtype=np.float32)

    def normal(self, x):
        return np.asarray(x, dtype=np.float32)


def test_low_memory_pdhg_relative_change_uses_separate_old_buffer() -> None:
    shape = (4, 4, 4)
    cfg = MBIRConfig(
        solver="pdhg_low_memory",
        lambda_tv=0.0,
        max_admm_iterations=1,
        pdhg_power_iterations=1,
        pdhg_dual_dtype="float32",
    )
    b = np.zeros(shape, dtype=np.float32)
    x0 = np.ones(shape, dtype=np.float32)

    result = PDHGTVMBIRReconstructor(IdentityOperator(shape), cfg).reconstruct(b, x0=x0)

    assert result.metrics
    rel_dx = result.metrics[0].relative_x_change
    assert np.isfinite(rel_dx)
    assert 0.0 < rel_dx < 0.99
