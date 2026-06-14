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
    assert 'self.mbir_solver.addItems(["pdhg_gpu_resident", "auto", "admm", "pdhg_low_memory", "streaming_subset_tv"])' in source
    assert "gpu_resident = solver == \"pdhg_gpu_resident\"" in source
    assert "cfg.mbir.memory_mode = \"auto\"" in source
    assert "self._set_mbir_row_visible(\"memory_mode\", legacy_solver)" in source
    assert "self._set_mbir_row_visible(\"ordered_subset_count\", admm_possible and memory_mode == \"ordered_subsets\")" in source
