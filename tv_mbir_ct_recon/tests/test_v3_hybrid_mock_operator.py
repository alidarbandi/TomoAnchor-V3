from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from src.tigre_zsharded_operator import ZShardedOperatorTiming, ZShardedTigreOperator
from src.v3_residency import DeviceBufferPool, HybridResidencyManager, plan_v3_hybrid_residency
from src.config import ZShardedADMMConfig
from src.memory_utils import GPUMemoryInfo
from src.sharded_array import ShardedVolume
from src.zshard_geometry import partition_volume_z


class _FakeBackend:
    cp = np

    def __init__(self) -> None:
        self.forward_calls = 0
        self.backproject_calls = 0

    def forward_shard_into(self, volume, geo, angles, out, *, output_device_id=None, prepared=None) -> None:
        self.forward_calls += 1
        factors = np.arange(1, len(angles) + 1, dtype=np.float32)[:, None, None]
        out[...] = np.sum(volume, dtype=np.float32) * factors

    def backproject_shard_into(self, projections, geo, angles, out, *, output_device_id=None, prepared=None) -> None:
        self.backproject_calls += 1
        out[...] = np.sum(projections, dtype=np.float32) / float(out.size)


def _mock_operator() -> ZShardedTigreOperator:
    shards = partition_volume_z((4, 2, 2), 2)
    cfg = ZShardedADMMConfig(residency_mode="device_tigre_hybrid", projection_batch_size=2, shard_count=2)
    plan = plan_v3_hybrid_residency(
        (4, 2, 2),
        (2, 2),
        4,
        projection_batch_size=2,
        shard_count=2,
        gpu_ids=(0,),
        residency_mode="device_tigre_hybrid",
        gmres_restart=4,
        config=cfg,
        gpu_memory_infos=(GPUMemoryInfo(0, "fake", 24.0, 24.0),),
        native_bridge_available=True,
    )
    op = object.__new__(ZShardedTigreOperator)
    op.params = SimpleNamespace(volume_voxels=(4, 2, 2), detector_pixels=(2, 2))
    op.angles = np.arange(4, dtype=np.float32)
    op.volume_shards = shards
    op.shard_params = tuple(SimpleNamespace(origin_offset_mm=(0.0, 0.0, 0.0)) for _ in shards)
    op._geometries = tuple(SimpleNamespace(index=i) for i, _ in enumerate(shards))
    op.gpu_ids = (0,)
    op.use_gpu = True
    op.gpuids = None
    op.projection_batch_size = 2
    op.logger = None
    op.cancel_check = None
    op.timing = ZShardedOperatorTiming()
    op.device_backend = _FakeBackend()
    op._device_streamed = False
    op._device_hybrid = True
    op.xp = np
    op.projection_device_id = None
    op.config = cfg
    op.hybrid_plan = plan
    op.buffer_pool = DeviceBufferPool(np, {})
    op.residency_manager = HybridResidencyManager(np, plan, op.buffer_pool)
    op._prepared_angle_batches = {}
    op._projection_data_cache = {}
    op.residency_mode = "device_tigre_hybrid"
    return op


def test_hybrid_mock_forward_sum_preserves_global_shard_sum() -> None:
    op = _mock_operator()
    x_np = np.arange(16, dtype=np.float32).reshape(4, 2, 2)
    x = ShardedVolume.from_numpy(x_np, op.volume_shards)
    y = op.forward_sum(x, np.array([0, 1], dtype=np.int64))
    expected = np.zeros((2, 2, 2), dtype=np.float32)
    for shard in x.shards:
        expected += np.sum(shard, dtype=np.float32) * np.array([1, 2], dtype=np.float32)[:, None, None]
    np.testing.assert_allclose(y, expected)


def test_hybrid_mock_normal_uploads_each_shard_once_for_full_window() -> None:
    op = _mock_operator()
    x_np = np.arange(16, dtype=np.float32).reshape(4, 2, 2)
    x = ShardedVolume.from_numpy(x_np, op.volume_shards)
    out = op.normal(x).concat_to_numpy()
    assert out.shape == x_np.shape
    assert op.timing.device_cache_misses == len(op.volume_shards)
    assert op.timing.device_cache_hits == 0
    assert op.timing.h2d_volume_gib > 0.0
    assert op.device_backend.forward_calls == len(op.volume_shards) * len(op.iter_angle_batches())


def test_hybrid_mock_backprojection_uploads_projection_batch_once() -> None:
    op = _mock_operator()
    y = np.ones((2, 2, 2), dtype=np.float32)
    out = op.backproject_to_shards(y, np.array([0, 1], dtype=np.int64))
    assert out.concat_to_numpy().shape == (4, 2, 2)
    assert op.timing.h2d_projection_gib == y.nbytes / 1024.0**3
    assert op.device_backend.backproject_calls == len(op.volume_shards)
