from __future__ import annotations

from pathlib import Path


def test_requested_left_panels_are_wired_as_collapsible_sections() -> None:
    source = (Path(__file__).resolve().parents[1] / "src" / "gui" / "main_window.py").read_text(encoding="utf-8")

    assert "class CollapsibleSection" in source
    for key in (
        "dataset_input",
        "metadata",
        "preprocessing",
        "geometry",
        "alignment",
        "mbir_solver",
        "fast_anchor_recon",
    ):
        assert f'collapsible_key="{key}"' in source

    assert 'QGroupBox("Image display")' in source
    assert 'QGroupBox("Run controls")' in source
    assert 'collapsible_key="run_controls"' not in source


def test_mbir_solver_panel_has_solver_first_and_solver_driven_visibility() -> None:
    source = (Path(__file__).resolve().parents[1] / "src" / "gui" / "main_window.py").read_text(encoding="utf-8")
    mbir_section = source.split("def _build_mbir_group", 1)[1].split("def _build_fast_recon_group", 1)[0]

    assert mbir_section.index('"solver", "Solver"') < mbir_section.index('"lambda_tv", "lambda TV"')
    assert '"pdhg_gpu_resident"' in mbir_section
    assert '"tigre_zsharded_admm_gmres"' in mbir_section
    assert '"streaming_subset_tv"' in mbir_section
    assert "gpu_resident = solver == \"pdhg_gpu_resident\"" in source
    assert "v3_solver = solver == \"tigre_zsharded_admm_gmres\"" in source
    assert "cfg.mbir.memory_mode = \"auto\"" in source
    assert "self._set_mbir_row_visible(\"memory_mode\", legacy_solver)" in source
    assert "self._set_mbir_row_visible(\"ordered_subset_count\", admm_possible and memory_mode == \"ordered_subsets\")" in source


def test_memory_estimate_does_not_require_anchor_inputs_for_standard_mbir() -> None:
    source = (Path(__file__).resolve().parents[1] / "src" / "gui" / "main_window.py").read_text(encoding="utf-8")

    assert "Standard MBIR estimate is unaffected" in source
    assert "MBIR-lite estimate uses main projections only" in source
    assert "Anchor projection folder and anchor metadata CSV are required for an MBIR-lite memory estimate" not in source


def test_metrics_tab_uses_positive_iteration_counts_for_solver_panels() -> None:
    source = (Path(__file__).resolve().parents[1] / "src" / "gui" / "plot_widgets.py").read_text(encoding="utf-8")

    assert "v3_solver = _is_v3_solver_key(solver)" in source
    assert 'if not v3_solver and _rows_have_finite_values(rows, "cg_residual")' in source
    assert 'if not v3_solver and _rows_have_positive_values(rows, "cg_iterations")' in source
    assert 'if v3_solver and _rows_have_finite_values(rows, "gmres_relative_residual")' in source
    assert 'if v3_solver and _rows_have_positive_values(rows, "gmres_iterations")' in source
    assert 'if v3_solver and _rows_have_any_positive_values(rows, ("operator_forward_seconds", "operator_backproject_seconds"))' in source
    assert 'if v3_solver and _rows_have_any_positive_values(rows, ("h2d_total_gib", "d2h_total_gib"))' in source
    assert 'if v3_solver and _rows_have_any_positive_values(rows, ("device_cache_hits", "device_cache_misses"))' in source
    assert 'if v3_solver and _rows_have_any_positive_values(rows, ("buffer_reuses", "buffer_allocations", "pool_trims"))' in source
    assert 'if _rows_have_finite_values(rows, "cg_iterations")' not in source
