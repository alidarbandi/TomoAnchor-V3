from __future__ import annotations

from collections.abc import MutableMapping
import os
import subprocess
import sys
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent / "tv_mbir_ct_recon"
PROJECT_ENV_PYTHON = Path(__file__).resolve().parent / ".micromamba" / "envs" / "tomoanchor-v3" / "python.exe"
TOMOANCHOR_ENV_PYTHON = Path.home() / "micromamba" / "envs" / "tomoanchor-v3" / "python.exe"
LEGACY_TOMOGRAM_RECON_PYTHON = (
    Path.home() / "AppData" / "Local" / "anaconda3" / "envs" / "tomogram-recon" / "python.exe"
)
ENV_PATH_SUBDIRS = (
    "Library/mingw-w64/bin",
    "Library/usr/bin",
    "Library/bin",
    "Scripts",
    "bin",
)


def _candidate_env_pythons() -> tuple[Path, ...]:
    override = os.environ.get("TOMOANCHOR_PYTHON", "").strip()
    candidates = []
    if override:
        candidates.append(Path(override).expanduser())
    candidates.extend((PROJECT_ENV_PYTHON, TOMOANCHOR_ENV_PYTHON, LEGACY_TOMOGRAM_RECON_PYTHON))
    return tuple(candidates)


def _prepend_env_paths(env: MutableMapping[str, str], env_root: Path) -> None:
    entries = [env_root / subdir for subdir in ENV_PATH_SUBDIRS]
    entries.append(env_root)
    existing = [str(path) for path in entries if path.exists()]
    if not existing:
        return
    current_path = env.get("PATH", "")
    env["PATH"] = os.pathsep.join([*existing, current_path]) if current_path else os.pathsep.join(existing)


def _add_current_process_dll_dirs(env_root: Path) -> None:
    if not hasattr(os, "add_dll_directory"):
        return
    for subdir in ENV_PATH_SUBDIRS:
        path = env_root / subdir
        if not path.exists():
            continue
        try:
            os.add_dll_directory(str(path))
        except OSError:
            pass


def _configure_cuda_env_vars(env: MutableMapping[str, str], env_root: Path) -> None:
    libbin = env_root / "Library" / "bin"
    if not any(libbin.glob("nvrtc-builtins64_*.dll")):
        return
    root_text = str(env_root)
    for name in ("CUDA_PATH", "CUDA_HOME", "CUDA_ROOT"):
        env[name] = root_text
    conda_meta = env_root / "conda-meta"
    if not conda_meta.exists():
        return
    for meta in conda_meta.glob("cuda-version-*.json"):
        version_text = meta.name.removeprefix("cuda-version-").split("-", 1)[0].strip()
        if not version_text:
            continue
        env[f"CUDA_PATH_V{version_text.replace('.', '_')}"] = root_text


def _reexec_in_project_environment() -> None:
    try:
        current = Path(sys.executable).resolve()
    except OSError:
        return

    target = None
    for candidate in _candidate_env_pythons():
        if not candidate.exists():
            continue
        try:
            resolved = candidate.resolve()
        except OSError:
            continue
        if current == resolved:
            _prepend_env_paths(os.environ, resolved.parent)
            _configure_cuda_env_vars(os.environ, resolved.parent)
            _add_current_process_dll_dirs(resolved.parent)
            return
        if target is None:
            target = resolved

    if target is None or os.environ.get("TOMOANCHOR_NO_ENV_REEXEC", "").strip().lower() in {"1", "true", "yes"}:
        return

    env = dict(os.environ)
    env["TOMOANCHOR_NO_ENV_REEXEC"] = "1"
    _prepend_env_paths(env, target.parent)
    _configure_cuda_env_vars(env, target.parent)
    completed = subprocess.run([str(target), str(Path(__file__).resolve()), *sys.argv[1:]], env=env, check=False)
    raise SystemExit(int(completed.returncode))


_reexec_in_project_environment()
sys.path.insert(0, str(PROJECT_DIR))

from app import main  # noqa: E402


if __name__ == "__main__":
    raise SystemExit(main())
