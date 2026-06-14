from __future__ import annotations

from pathlib import Path

from src.config import AppConfig
from src.gpu_pdhg_memory import plan_gpu_pdhg_memory
from src.pipeline import _normalize_solver


def test_gpu_resident_config_round_trips_from_partial_yaml_dict() -> None:
    cfg = AppConfig.from_dict(
        {
            "mbir": {"solver": "pdhg_gpu_resident"},
            "gpu_pdhg": {
                "enabled": True,
                "batch_views": 8,
                "tv_dual_dtype": "float32",
                "checkpoint_every": 11,
            },
        }
    )

    assert cfg.mbir.solver == "pdhg_gpu_resident"
    assert cfg.gpu_pdhg.enabled
    assert cfg.gpu_pdhg.batch_views == 8
    assert cfg.gpu_pdhg.tv_dual_dtype == "float32"
    assert cfg.gpu_pdhg.checkpoint_every == 11
    assert _normalize_solver(cfg.mbir.solver) == "pdhg_gpu_resident"


def test_gpu_resident_is_default_solver_for_new_configs() -> None:
    cfg = AppConfig()

    assert cfg.mbir.solver == "pdhg_gpu_resident"
    assert cfg.gpu_pdhg.enabled is True


def test_gpu_resident_memory_planner_auto_batch_is_conservative_for_a5000() -> None:
    cfg = AppConfig().gpu_pdhg
    plan = plan_gpu_pdhg_memory(
        (256, 256, 256),
        (721, 512, 512),
        cfg,
        gpu_count=2,
        min_free_vram_gb=24.0,
    )

    assert 1 <= plan.batch_views <= 32
    assert plan.tv_dual_dtype == "float16"
    assert plan.per_gpu_required_gb > 0.0
    assert any("GPU-resident PDHG memory plan" in line for line in plan.report_lines())


def test_gui_mbir_run_preflight_includes_gpu_resident_memory_plan() -> None:
    source = (Path(__file__).resolve().parents[1] / "src" / "gui" / "main_window.py").read_text(encoding="utf-8")

    assert "GPU-resident PDHG preflight" in source
    assert "plan_gpu_pdhg_memory" in source
    assert "gpu_resident_internal" in source
    assert "Resident PDHG estimate is within the configured memory limits." in source
    assert "Review the resident memory plan before starting." in source
    assert "GPU PDHG iterations" in source
    assert "cfg.gpu_pdhg.max_iterations = self.gpu_pdhg_iterations.value()" in source
