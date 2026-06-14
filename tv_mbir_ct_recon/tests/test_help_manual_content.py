from __future__ import annotations

from pathlib import Path


def test_help_manual_documents_gpu_resident_pdhg_workflow() -> None:
    source = (Path(__file__).resolve().parents[1] / "src" / "gui" / "help_manual.py").read_text(encoding="utf-8")

    assert 'href="#gpu-resident-pdhg"' in source
    assert '<h2 id="gpu-resident-pdhg">GPU-Resident PDHG Workflow</h2>' in source
    assert '<h3 id="gpu-resident-parameters">GPU-Resident PDHG Parameters</h3>' in source
    assert "GPU PDHG batch views" in source
    assert "GPU PDHG memory safety" in source
    assert "Require true GPU residency" in source
    assert "ASTRA was removed from the production" in source
    assert "Do I need CuPy?" in source
    assert "Yes for <code>pdhg_gpu_resident</code>" in source


def test_help_manual_has_no_stale_gpu_resident_guidance() -> None:
    source = (Path(__file__).resolve().parents[1] / "src" / "gui" / "help_manual.py").read_text(encoding="utf-8")

    assert "Calculates a fresh memory overview for standard MBIR and MBIR-lite" in source
    assert "core MBIR graphs plus optional solver-specific graphs" in source
    assert "Resident PDHG requires CuPy regardless" in source
    assert "Legacy TIGRE mode" in source

    stale_phrases = (
        "Calculates a fresh MBIR-lite RAM and GPU-memory estimate",
        "The Metrics tab shows six graphs during MBIR",
        "CuPy is optional and not required for the current GUI path",
        "Watch current iteration, CG progress",
        "For PDHG lower pdhg_step_safety in YAML",
        "Runs preprocessing, initialization, and TV-MBIR with the selected solver and memory mode.",
    )
    for phrase in stale_phrases:
        assert phrase not in source
