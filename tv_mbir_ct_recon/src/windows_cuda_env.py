from __future__ import annotations

from collections.abc import MutableMapping
import os
import sys
from pathlib import Path


ENV_PATH_SUBDIRS = (
    "Library/mingw-w64/bin",
    "Library/usr/bin",
    "Library/bin",
    "Scripts",
    "bin",
)


def prepend_env_paths(env: MutableMapping[str, str], env_root: Path) -> None:
    entries = [env_root / subdir for subdir in ENV_PATH_SUBDIRS]
    entries.append(env_root)
    existing = [str(path) for path in entries if path.exists()]
    if not existing:
        return
    current_path = env.get("PATH", "")
    env["PATH"] = os.pathsep.join([*existing, current_path]) if current_path else os.pathsep.join(existing)


def add_current_process_dll_dirs(env_root: Path) -> None:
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


def configure_cuda_env_for_current_python(env: MutableMapping[str, str] | None = None) -> Path | None:
    if os.name != "nt":
        return None
    try:
        env_root = Path(sys.executable).resolve().parent
    except OSError:
        return None
    libbin = env_root / "Library" / "bin"
    if not libbin.exists():
        return None

    target_env = os.environ if env is None else env
    prepend_env_paths(target_env, env_root)
    _configure_cuda_root_vars(target_env, env_root)

    if env is None:
        add_current_process_dll_dirs(env_root)
    return env_root


def _configure_cuda_root_vars(env: MutableMapping[str, str], env_root: Path) -> None:
    libbin = env_root / "Library" / "bin"
    if not any(libbin.glob("nvrtc-builtins64_*.dll")):
        return
    root_text = str(env_root)
    for name in ("CUDA_PATH", "CUDA_HOME", "CUDA_ROOT"):
        env[name] = root_text
    for name in _versioned_cuda_path_vars(env_root):
        env[name] = root_text


def _versioned_cuda_path_vars(env_root: Path) -> tuple[str, ...]:
    conda_meta = env_root / "conda-meta"
    if not conda_meta.exists():
        return ()
    names: list[str] = []
    for meta in conda_meta.glob("cuda-version-*.json"):
        version_text = meta.name.removeprefix("cuda-version-").split("-", 1)[0].strip()
        if not version_text:
            continue
        names.append(f"CUDA_PATH_V{version_text.replace('.', '_')}")
    return tuple(dict.fromkeys(names))
