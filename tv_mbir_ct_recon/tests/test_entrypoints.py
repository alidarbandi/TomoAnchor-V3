from __future__ import annotations

from pathlib import Path


def test_root_mbir_launcher_reexecs_tomogram_recon_environment() -> None:
    source = (Path(__file__).resolve().parents[2] / "mbir.py").read_text(encoding="utf-8")

    assert "tomogram-recon" in source
    assert "TOMOANCHOR_NO_ENV_REEXEC" in source
    assert "subprocess.run" in source
    assert "from app import main" in source
