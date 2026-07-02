from __future__ import annotations

import argparse
import os
import shutil
import site
import subprocess
import sys
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
NATIVE_DIR = ROOT / "native" / "tigre_device"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build TomoAnchor V3 TIGRE device-pointer backend.")
    parser.add_argument("--tigre-source", default=str(ROOT / "tools" / "TIGRE"), help="Path to an upstream TIGRE source checkout.")
    parser.add_argument("--install-dir", default="", help="Directory where compiled modules should be copied. Defaults to active site-packages.")
    parser.add_argument("--keep-build-dir", action="store_true", help="Keep the temporary setup directory for inspection.")
    parser.add_argument("--preflight-only", action="store_true", help="Check local native build tools and exit.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    tigre_source = Path(args.tigre_source).resolve()
    if not tigre_source.exists():
        raise FileNotFoundError(f"TIGRE source checkout not found: {tigre_source}")
    setup_py = tigre_source / "setup.py"
    if not setup_py.exists():
        raise FileNotFoundError(f"TIGRE setup.py not found: {setup_py}")
    build_env, preflight_lines = _native_build_environment()
    print("\n".join(preflight_lines))
    if args.preflight_only:
        return 0
    install_dir = Path(args.install_dir).resolve() if args.install_dir else _default_site_packages()
    install_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="tomoanchor_tigre_device_", dir=str(ROOT)) as tmp:
        tmp_path = Path(tmp)
        generated_setup = tmp_path / "setup_tomoanchor_tigre_device.py"
        generated_setup.write_text(_generated_setup_text(tigre_source), encoding="utf-8")
        subprocess.run(
            [sys.executable, str(generated_setup), "build_ext", "--inplace"],
            cwd=str(tigre_source),
            check=True,
            env=build_env,
        )
        copied = []
        for pattern in ("tomoanchor_tigre_device_ax*.pyd", "tomoanchor_tigre_device_ax*.so", "tomoanchor_tigre_device_atb*.pyd", "tomoanchor_tigre_device_atb*.so"):
            for module_path in [*tigre_source.glob(pattern), *(tigre_source / "Python").glob(pattern)]:
                target = install_dir / module_path.name
                shutil.copy2(module_path, target)
                copied.append(target)
        if not copied:
            raise RuntimeError("Build finished but no tomoanchor_tigre_device extension modules were found.")
        print("Installed TIGRE device backend modules:")
        for path in copied:
            print(f"  {path}")
        if args.keep_build_dir:
            keep = ROOT / "build" / tmp_path.name
            keep.parent.mkdir(parents=True, exist_ok=True)
            if keep.exists():
                shutil.rmtree(keep)
            shutil.copytree(tmp_path, keep)
            print(f"Kept generated setup in {keep}")
    return 0


def _native_build_environment() -> tuple[dict[str, str], list[str]]:
    env = os.environ.copy()
    cuda_home = _find_cuda_home()
    lines = [
        "TomoAnchor TIGRE device backend native build preflight",
        "-----------------------------------------------------",
    ]
    if cuda_home is None:
        raise RuntimeError(
            "CUDA Toolkit with nvcc was not found. Install the NVIDIA CUDA Toolkit, or install a conda CUDA compiler "
            "package into this environment, then rerun this script."
        )
    env["CUDA_HOME"] = str(cuda_home)
    env["CUDA_PATH"] = str(cuda_home)
    env["PATH"] = str(cuda_home / "bin") + os.pathsep + env.get("PATH", "")
    lines.append(f"CUDA Toolkit home: {cuda_home}")
    lines.append(f"nvcc: {_nvcc_path(cuda_home)}")
    if sys.platform == "win32":
        cl_path = _find_executable("cl.exe")
        if cl_path is None:
            raise RuntimeError(
                "MSVC cl.exe was not found. On Windows, CUDA extension builds require Microsoft C++ Build Tools "
                "or Visual Studio with the Desktop development with C++ workload. Open a Developer PowerShell, "
                "or install Build Tools, then rerun this script."
            )
        lines.append(f"MSVC cl.exe: {cl_path}")
    else:
        compiler = _find_executable("g++") or _find_executable("gcc") or _find_executable("cc")
        if compiler is None:
            raise RuntimeError("A C/C++ compiler was not found on PATH.")
        lines.append(f"Host compiler: {compiler}")
    return env, lines


def _find_cuda_home() -> Path | None:
    candidates: list[Path] = []
    for name in ("CUDA_HOME", "CUDA_PATH"):
        value = os.environ.get(name)
        if value:
            candidates.append(Path(value))
    nvcc = _find_executable("nvcc.exe" if sys.platform == "win32" else "nvcc")
    if nvcc is not None:
        candidates.append(nvcc.parent.parent)
    if sys.platform == "win32":
        candidates.extend(sorted(Path("C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA").glob("v*"), reverse=True))
        candidates.extend([Path(sys.prefix) / "Library", Path(sys.prefix)])
    else:
        candidates.extend([Path(sys.prefix), Path("/usr/local/cuda")])
    for candidate in candidates:
        if _valid_cuda_home(candidate):
            return candidate.resolve()
    return None


def _valid_cuda_home(path: Path) -> bool:
    if not path:
        return False
    nvcc = _nvcc_path(path)
    include = path / "include"
    if sys.platform == "win32":
        lib = path / "lib" / "x64"
    else:
        lib = path / "lib64"
        if not lib.exists():
            lib = path / "lib"
    return nvcc.exists() and include.exists() and lib.exists()


def _nvcc_path(cuda_home: Path) -> Path:
    name = "nvcc.exe" if sys.platform == "win32" else "nvcc"
    return cuda_home / "bin" / name


def _find_executable(name: str) -> Path | None:
    found = shutil.which(name)
    return Path(found).resolve() if found else None


def _default_site_packages() -> Path:
    candidates = [Path(value) for value in site.getsitepackages()]
    for path in candidates:
        if path.exists():
            return path
    return Path(sys.prefix) / "Lib" / "site-packages"


def _generated_setup_text(tigre_source: Path) -> str:
    source = (tigre_source / "setup.py").read_text(encoding="utf-8")
    prefix = source.split("Ax_ext = Extension", 1)[0]
    python_dir = (tigre_source / "Python").as_posix()
    shim = (NATIVE_DIR / "tomoanchor_cuda_copy_shim.hpp").as_posix()
    ax_pyx = (NATIVE_DIR / "tomoanchor_tigre_device_ax.pyx").as_posix()
    atb_pyx = (NATIVE_DIR / "tomoanchor_tigre_device_atb.pyx").as_posix()
    forced_include = _forced_include_flags(shim)
    return prefix + f'''

if r"{python_dir}" not in sys.path:
    sys.path.insert(0, r"{python_dir}")

device_extra_compile_args = {{
    "cxx": {forced_include["cxx"]!r},
    "nvcc": {forced_include["nvcc"]!r},
}}

tomoanchor_device_ax_ext = Extension(
    "tomoanchor_tigre_device_ax",
    sources=include_headers(
        [
            "Common/CUDA/projection.cpp",
            "Common/CUDA/TIGRE_common.cpp",
            "Common/CUDA/Siddon_projection.cu",
            "Common/CUDA/Siddon_projection_parallel.cu",
            "Common/CUDA/ray_interpolated_projection.cu",
            "Common/CUDA/ray_interpolated_projection_parallel.cu",
            "Common/CUDA/GpuIds.cpp",
            r"{ax_pyx}",
        ],
        sdist=False,
    ),
    define_macros=define_macros,
    library_dirs=[CUDA["lib64"]],
    libraries=["cudart"],
    language="c++",
    runtime_library_dirs=[CUDA["lib64"]] if not IS_WINDOWS else None,
    include_dirs=[NUMPY_INCLUDE, CUDA["include"], "Common/CUDA/", "Python/", r"{NATIVE_DIR.as_posix()}"],
    extra_compile_args=device_extra_compile_args,
)

tomoanchor_device_atb_ext = Extension(
    "tomoanchor_tigre_device_atb",
    sources=include_headers(
        [
            "Common/CUDA/TIGRE_common.cpp",
            "Common/CUDA/voxel_backprojection.cu",
            "Common/CUDA/voxel_backprojection2.cu",
            "Common/CUDA/voxel_backprojection_parallel.cu",
            "Common/CUDA/GpuIds.cpp",
            "Common/CUDA/gpuUtils.cu",
            r"{atb_pyx}",
        ],
        sdist=False,
    ),
    define_macros=define_macros,
    library_dirs=[CUDA["lib64"]],
    libraries=["cudart"],
    language="c++",
    runtime_library_dirs=[CUDA["lib64"]] if not IS_WINDOWS else None,
    include_dirs=[NUMPY_INCLUDE, CUDA["include"], "Common/CUDA/", "Python/", r"{NATIVE_DIR.as_posix()}"],
    extra_compile_args=device_extra_compile_args,
)

setup(
    ext_modules=[tomoanchor_device_ax_ext, tomoanchor_device_atb_ext],
    cmdclass={{"build_ext": BuildExtension}},
    zip_safe=False,
)
'''


def _forced_include_flags(header: str) -> dict[str, list[str]]:
    if sys.platform == "win32":
        return {"cxx": [f"/FI{header}"], "nvcc": ["-include", header]}
    return {"cxx": ["-include", header], "nvcc": ["-include", header]}


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2)
