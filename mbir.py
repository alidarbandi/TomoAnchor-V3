from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent / "tv_mbir_ct_recon"
TOMOGRAM_RECON_PYTHON = Path.home() / "AppData" / "Local" / "anaconda3" / "envs" / "tomogram-recon" / "python.exe"


def _reexec_in_tomogram_recon() -> None:
    if os.environ.get("TOMOANCHOR_NO_ENV_REEXEC", "").strip().lower() in {"1", "true", "yes"}:
        return
    if not TOMOGRAM_RECON_PYTHON.exists():
        return
    try:
        current = Path(sys.executable).resolve()
        target = TOMOGRAM_RECON_PYTHON.resolve()
    except OSError:
        return
    if current == target:
        return
    env = dict(os.environ)
    env["TOMOANCHOR_NO_ENV_REEXEC"] = "1"
    completed = subprocess.run([str(target), str(Path(__file__).resolve()), *sys.argv[1:]], env=env, check=False)
    raise SystemExit(int(completed.returncode))


_reexec_in_tomogram_recon()
sys.path.insert(0, str(PROJECT_DIR))

from app import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main())
