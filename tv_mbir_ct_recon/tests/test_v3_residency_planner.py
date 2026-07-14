from __future__ import annotations

import pytest

from src.config import ZShardedADMMConfig
from src.memory_utils import GPUMemoryInfo, SystemMemoryInfo
from src.v3_residency import V3ResidencyPlanError, plan_v3_hybrid_residency


def _plan(
    *,
    mode: str = "auto",
    cfg: ZShardedADMMConfig | None = None,
    gpu: GPUMemoryInfo | None = None,
    native: bool = True,
    volume: tuple[int, int, int] = (1010, 1010, 1010),
    detector: tuple[int, int] = (1010, 1010),
    views: int = 201,
):
    cfg = cfg or ZShardedADMMConfig(residency_mode=mode, shard_count="auto", gmres_restart=12)
    return plan_v3_hybrid_residency(
        volume,
        detector,
        views,
        projection_batch_size=int(cfg.projection_batch_size),
        shard_count=cfg.shard_count,
        gpu_ids=(0,),
        residency_mode=mode,
        gmres_restart=int(cfg.gmres_restart),
        config=cfg,
        system_memory_info=SystemMemoryInfo(total_gb=256.0, available_gb=200.0),
        gpu_memory_infos=(gpu or GPUMemoryInfo(0, "Fake GPU", 24.0, 24.0),),
        native_bridge_available=native,
    )


def test_a5000_like_auto_uses_hybrid_not_resident() -> None:
    cfg = ZShardedADMMConfig(
        residency_mode="auto",
        require_strict_gpu_residency=True,
        shard_count="auto",
        projection_batch_size=32,
        gmres_restart=12,
        vram_safety_fraction=0.75,
        min_free_vram_gb=2.0,
    )
    plan = _plan(mode="auto", cfg=cfg, gpu=GPUMemoryInfo(0, "RTX A5000", 24.0, 24.0))
    assert plan.effective_mode == "device_tigre_hybrid"
    assert plan.execution_strategy == "hybrid_full_current_vector"
    assert plan.full_resident_solver_per_gpu_gib > plan.device_infos[0].usable_gib
    assert any("host canonical" in item for item in plan.recommendations)


def test_h100_like_does_not_select_resident_just_because_gpu_is_large() -> None:
    cfg = ZShardedADMMConfig(
        residency_mode="auto",
        require_strict_gpu_residency=True,
        shard_count="auto",
        projection_batch_size=64,
        gmres_restart=12,
        vram_safety_fraction=0.85,
        min_free_vram_gb=4.0,
    )
    plan = _plan(mode="auto", cfg=cfg, gpu=GPUMemoryInfo(0, "H100", 80.0, 80.0))
    assert plan.effective_mode == "device_tigre_hybrid"
    assert plan.execution_strategy in {"hybrid_full_current_vector", "hybrid_shard_group"}
    assert plan.full_resident_solver_per_gpu_gib > plan.device_infos[0].usable_gib


def test_tiny_volume_auto_may_select_resident_when_it_fits() -> None:
    cfg = ZShardedADMMConfig(residency_mode="auto", shard_count=1, projection_batch_size=4, gmres_restart=4)
    plan = _plan(
        mode="auto",
        cfg=cfg,
        gpu=GPUMemoryInfo(0, "Small GPU", 12.0, 12.0),
        volume=(16, 16, 16),
        detector=(16, 16),
        views=8,
    )
    assert plan.effective_mode == "device_tigre_resident"
    assert plan.execution_strategy == "resident_full_solver"


def test_strict_native_missing_fails_closed() -> None:
    cfg = ZShardedADMMConfig(residency_mode="auto", require_strict_gpu_residency=True)
    plan = _plan(mode="auto", cfg=cfg, native=False)
    assert plan.status == "error"
    with pytest.raises(V3ResidencyPlanError):
        plan.raise_if_unavailable_or_forbidden()


def test_non_strict_native_missing_falls_back_to_staged() -> None:
    cfg = ZShardedADMMConfig(residency_mode="auto", require_strict_gpu_residency=False)
    plan = _plan(mode="auto", cfg=cfg, native=False)
    assert plan.status == "fallback"
    assert plan.effective_mode == "staged_tigre"
    assert plan.execution_strategy == "staged_tigre"


def test_requested_streamed_is_honored() -> None:
    cfg = ZShardedADMMConfig(residency_mode="device_tigre_streamed")
    plan = _plan(mode="device_tigre_streamed", cfg=cfg)
    assert plan.effective_mode == "device_tigre_streamed"
    assert plan.execution_strategy == "streamed_single_shard"


def test_requested_resident_with_required_full_residency_fails_when_insufficient() -> None:
    cfg = ZShardedADMMConfig(residency_mode="device_tigre_resident", require_full_solver_residency=True)
    plan = _plan(mode="device_tigre_resident", cfg=cfg, gpu=GPUMemoryInfo(0, "RTX A5000", 24.0, 24.0))
    assert plan.status == "error"
    assert plan.execution_strategy == "unavailable"


def test_projection_residency_full_stack_or_windowed() -> None:
    full = _plan(mode="auto", cfg=ZShardedADMMConfig(residency_mode="auto", projection_batch_size=16))
    assert full.projection_residency == "full_stack_gpu"
    assert full.projection_window_views == full.projection_count

    cfg = ZShardedADMMConfig(
        residency_mode="auto",
        projection_batch_size=16,
        projection_residency="full_stack_gpu",
        projection_window_views="auto",
    )
    windowed = _plan(
        mode="auto",
        cfg=cfg,
        gpu=GPUMemoryInfo(0, "Small GPU", 12.0, 12.0),
        detector=(4096, 4096),
        views=512,
    )
    assert windowed.projection_residency == "windowed_gpu"
    assert 1 <= windowed.projection_window_views < windowed.projection_count
    assert any("Projection full-stack residency was requested" in item for item in windowed.warnings)


def test_high_host_state_recommends_lower_gmres_or_more_ram() -> None:
    plan = _plan(mode="auto")
    text = "\n".join(plan.recommendations + plan.warnings)
    assert "gmres_restart" in text
    assert "more RAM" in text
