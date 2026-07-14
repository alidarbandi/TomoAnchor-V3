from __future__ import annotations

from pathlib import Path

from src.windows_cuda_env import _versioned_cuda_path_vars, configure_cuda_env_for_current_python


def test_versioned_cuda_path_vars_reads_conda_meta(tmp_path: Path) -> None:
    conda_meta = tmp_path / "conda-meta"
    conda_meta.mkdir()
    (conda_meta / "cuda-version-11.8-h70ddcb2_3.json").write_text("{}", encoding="utf-8")
    (conda_meta / "cuda-version-12.4-h70ddcb2_3.json").write_text("{}", encoding="utf-8")

    assert _versioned_cuda_path_vars(tmp_path) == ("CUDA_PATH_V11_8", "CUDA_PATH_V12_4")


def test_configure_cuda_env_for_current_python_overrides_stale_cuda_root(
    monkeypatch,
    tmp_path: Path,
) -> None:
    env_root = tmp_path / "env"
    libbin = env_root / "Library" / "bin"
    conda_meta = env_root / "conda-meta"
    libbin.mkdir(parents=True)
    conda_meta.mkdir()
    (libbin / "nvrtc-builtins64_118.dll").write_text("", encoding="utf-8")
    (conda_meta / "cuda-version-11.8-h70ddcb2_3.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr("src.windows_cuda_env.os.name", "nt")
    monkeypatch.setattr("src.windows_cuda_env.sys.executable", str(env_root / "python.exe"))
    env = {"CUDA_PATH": r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v10.1"}

    resolved = configure_cuda_env_for_current_python(env)

    assert resolved == env_root
    assert env["CUDA_PATH"] == str(env_root)
    assert env["CUDA_HOME"] == str(env_root)
    assert env["CUDA_ROOT"] == str(env_root)
    assert env["CUDA_PATH_V11_8"] == str(env_root)
    assert str(libbin) in env["PATH"]
