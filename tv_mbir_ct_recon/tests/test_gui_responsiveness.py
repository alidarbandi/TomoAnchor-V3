from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest


def _qt_probe_succeeds() -> bool:
    code = (
        "import os, sys; "
        "os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen'); "
        f"sys.path.insert(0, {str(Path(__file__).resolve().parents[1]).__repr__()}); "
        "from src.gui.qt_compat import QApplication; "
        "app = QApplication.instance() or QApplication([]); "
        "from src.gui.plot_widgets import MetricsPlotWidget; "
        "from src.gui.preview_widgets import HistogramLevelWidget, TomogramViewWidget; "
        "widgets = [MetricsPlotWidget(), HistogramLevelWidget(), TomogramViewWidget()]; "
        "[widget.close() for widget in widgets]; "
        "print('ok')"
    )
    try:
        completed = subprocess.run(
            [sys.executable, "-c", code],
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except Exception:
        return False
    return completed.returncode == 0


GUI_AVAILABLE = _qt_probe_succeeds()
pytestmark = pytest.mark.skipif(not GUI_AVAILABLE, reason="Qt GUI runtime is unavailable in this environment.")

if GUI_AVAILABLE:
    from src.admm_tv_mbir import ADMMIterationMetrics
    from src.config import AppConfig
    from src.gui.main_window import CollapsibleSection, TVMBIRMainWindow
    from src.gui.plot_widgets import MetricsPlotWidget, _load_preview_image_cached, _mbir_metric_row_from_object, _read_csv_rows_cached
    from src.gui.preview_widgets import HistogramLevelWidget, TomogramViewWidget
    from src.gui.qt_compat import QApplication, QWidget
else:
    ADMMIterationMetrics = AppConfig = CollapsibleSection = TVMBIRMainWindow = MetricsPlotWidget = HistogramLevelWidget = TomogramViewWidget = QApplication = QWidget = None

    def _load_preview_image_cached(*_args, **_kwargs):
        raise RuntimeError("Qt GUI runtime is unavailable.")

    def _read_csv_rows_cached(*_args, **_kwargs):
        raise RuntimeError("Qt GUI runtime is unavailable.")

    def _mbir_metric_row_from_object(*_args, **_kwargs):
        raise RuntimeError("Qt GUI runtime is unavailable.")


def _app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_csv_cache_invalidates_on_file_change(tmp_path) -> None:
    path = tmp_path / "scores.csv"
    path.write_text("filter,score_total\nhann,1.0\n", encoding="utf-8")

    rows1 = _read_csv_rows_cached(path)
    rows2 = _read_csv_rows_cached(path)

    assert rows1 is rows2
    assert rows1[0]["score_total"] == "1.0"

    time.sleep(0.02)
    path.write_text("filter,score_total\nhann,2.0\n", encoding="utf-8")

    rows3 = _read_csv_rows_cached(path)

    assert rows3 is not rows1
    assert rows3[0]["score_total"] == "2.0"


def test_preview_cache_invalidates_on_npy_change(tmp_path) -> None:
    npy_path = tmp_path / "preview.npy"
    np.save(npy_path, np.arange(27, dtype=np.float32).reshape(3, 3, 3))

    image1 = _load_preview_image_cached(None, npy_path)
    image2 = _load_preview_image_cached(None, npy_path)

    assert image1 is image2

    time.sleep(0.02)
    np.save(npy_path, np.full((3, 3, 3), 5.0, dtype=np.float32))

    image3 = _load_preview_image_cached(None, npy_path)

    assert image3 is not image1
    assert image3 is not None
    assert np.allclose(image3, 5.0)


def test_metrics_polling_toggle_controls_timer(monkeypatch) -> None:
    _app()

    def _noop_start(self, sync_detail: bool, request_id: int) -> None:
        self._active_refresh_request_id = int(request_id)

    monkeypatch.setattr(MetricsPlotWidget, "_start_refresh_worker", _noop_start)

    widget = MetricsPlotWidget()
    widget.set_polling_enabled(False)
    assert not widget._poll_timer.isActive()

    widget.set_polling_enabled(True)
    assert widget._poll_timer.isActive()
    widget.close()


def test_live_mbir_metric_rows_include_v3_solver_columns() -> None:
    metric = ADMMIterationMetrics(
        iteration=1,
        objective=5.0,
        data_fidelity=4.5,
        tv_term=1.0,
        primal_residual=0.1,
        dual_residual=0.05,
        relative_x_change=0.01,
        cg_residual=float("nan"),
        cg_iterations=0,
        elapsed_s=2.0,
        solver="tigre_zsharded_admm_gmres",
        gmres_relative_residual=2e-3,
        gmres_iterations=7,
        gmres_restart=12,
        projection_batches=3,
        shard_count=4,
        gpu_count=1,
        residency_mode="device_tigre_hybrid",
        execution_strategy="hybrid_full_current_vector",
        projection_residency="windowed_gpu",
        vector_cache_policy="full_current_vector",
        projection_batch_size=16,
        projection_window_views=32,
        shard_group_slices=64,
        shard_group_count=2,
        full_current_vector_cached=True,
        operator_forward_calls=11,
        operator_backproject_calls=12,
        operator_forward_seconds=1.25,
        operator_backproject_seconds=2.5,
        h2d_volume_gib=3.0,
        d2h_volume_gib=4.0,
        h2d_projection_gib=0.5,
        d2h_projection_gib=0.25,
        h2d_total_gib=3.5,
        d2h_total_gib=4.25,
        device_cache_hits=7,
        device_cache_misses=2,
        buffer_reuses=5,
        buffer_allocations=3,
        pool_trims=1,
    )
    row = _mbir_metric_row_from_object(metric)
    assert row["gmres_relative_residual"] == 2e-3
    assert row["gmres_iterations"] == 7
    assert row["gmres_restart"] == 12
    assert row["projection_batches"] == 3
    assert row["shard_count"] == 4
    assert row["gpu_count"] == 1
    assert row["residency_mode"] == "device_tigre_hybrid"
    assert row["execution_strategy"] == "hybrid_full_current_vector"
    assert row["projection_residency"] == "windowed_gpu"
    assert row["vector_cache_policy"] == "full_current_vector"
    assert row["projection_batch_size"] == 16
    assert row["projection_window_views"] == 32
    assert row["shard_group_slices"] == 64
    assert row["shard_group_count"] == 2
    assert row["full_current_vector_cached"] is True
    assert row["operator_forward_calls"] == 11
    assert row["operator_backproject_calls"] == 12
    assert row["operator_forward_seconds"] == 1.25
    assert row["operator_backproject_seconds"] == 2.5
    assert row["h2d_volume_gib"] == 3.0
    assert row["d2h_volume_gib"] == 4.0
    assert row["h2d_projection_gib"] == 0.5
    assert row["d2h_projection_gib"] == 0.25
    assert row["h2d_total_gib"] == 3.5
    assert row["d2h_total_gib"] == 4.25
    assert row["device_cache_hits"] == 7
    assert row["device_cache_misses"] == 2
    assert row["buffer_reuses"] == 5
    assert row["buffer_allocations"] == 3
    assert row["pool_trims"] == 1


def test_anchor_memory_estimate_uses_main_only_when_anchor_inputs_missing() -> None:
    cfg = AppConfig()
    cfg.anchors.enabled = True

    total, final, lines = TVMBIRMainWindow._estimate_anchor_views_for_mbir_lite(object(), cfg)

    assert total == 0
    assert final == 0
    assert any("Standard MBIR estimate is unaffected" in line for line in lines)


def test_anchor_memory_estimate_uses_metadata_count_without_projection_folder(tmp_path) -> None:
    metadata = tmp_path / "anchors.csv"
    metadata.write_text("filename,angle_deg\na.tif,0\nb.tif,90\nc.tif,180\n", encoding="utf-8")
    cfg = AppConfig()
    cfg.anchors.enabled = True
    cfg.anchors.input.metadata_path = str(metadata)
    cfg.anchors.split.tune_count = 1
    cfg.anchors.split.qc_count = 1
    cfg.anchors.split.use_tune_anchors_in_final = True
    cfg.anchors.split.use_qc_anchors_in_final = False

    total, final, lines = TVMBIRMainWindow._estimate_anchor_views_for_mbir_lite(object(), cfg)

    assert total == 3
    assert final == 2
    assert any("using 3 anchor metadata rows" in line for line in lines)


def test_collapsible_section_toggles_content_and_remembers_state_callback() -> None:
    _app()
    states: list[bool] = []
    content = QWidget()
    section = CollapsibleSection("Dataset input", content, expanded=True, on_toggled=states.append)

    assert section.is_expanded()
    assert not content.isHidden()

    section.set_expanded(False)
    assert not section.is_expanded()
    assert content.isHidden()
    assert states[-1] is False

    section.set_expanded(True)
    assert section.is_expanded()
    assert not content.isHidden()
    assert states[-1] is True
    section.close()


def test_main_window_requested_left_panels_are_collapsible(monkeypatch) -> None:
    _app()
    monkeypatch.setattr("src.gui.main_window.nvidia_gpu_monitor_available", lambda: False)
    monkeypatch.setattr("src.gui.main_window.query_all_nvidia_gpu_memory", lambda: [])
    window = TVMBIRMainWindow()

    expected = {
        "dataset_input",
        "metadata",
        "preprocessing",
        "geometry",
        "alignment",
        "mbir_solver",
        "fast_anchor_recon",
    }
    assert expected.issubset(set(window._collapsible_sections))
    for key in expected:
        assert not window._collapsible_sections[key].is_expanded()

    window._collapsible_sections["metadata"].set_expanded(True)
    assert window._collapsible_states["metadata"] is True
    assert window._collapsible_sections["metadata"].is_expanded()
    assert "run_controls" not in window._collapsible_sections
    window.close()


def test_histogram_reuses_existing_image_without_rebuild(monkeypatch) -> None:
    _app()
    rebuild_calls: list[int] = []
    original = HistogramLevelWidget._rebuild_histogram

    def _wrapped(self) -> None:
        rebuild_calls.append(1)
        original(self)

    monkeypatch.setattr(HistogramLevelWidget, "_rebuild_histogram", _wrapped)

    widget = HistogramLevelWidget()
    image = np.arange(16, dtype=np.float32).reshape(4, 4)
    widget.set_image(image, (0.0, 15.0))
    widget.set_image(image, (2.0, 10.0))

    assert len(rebuild_calls) == 1
    widget.close()


def test_tomogram_slice_change_updates_only_active_view_and_reuses_artist(monkeypatch) -> None:
    _app()
    calls: list[str] = []
    original = TomogramViewWidget._image_for_view

    def _wrapped(self, view: str) -> np.ndarray:
        calls.append(view)
        return original(self, view)

    monkeypatch.setattr(TomogramViewWidget, "_image_for_view", _wrapped)

    widget = TomogramViewWidget()
    volume = np.arange(5 * 4 * 3, dtype=np.float32).reshape(5, 4, 3)
    widget.show_volume(volume, "Tomogram")

    assert calls == ["Axial", "Coronal", "Sagittal"]

    artist = widget._image_artist
    calls.clear()
    widget._set_current_slice(1)

    assert calls == ["Axial"]

    widget.set_levels(0.0, 10.0)
    assert widget._image_artist is artist
    widget.close()
