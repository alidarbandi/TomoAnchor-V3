# TomoAnchor V3 Installation Guide

This guide installs TomoAnchor V3 for GUI use, headless reconstruction, and the optional strict
`device_tigre_hybrid` GPU-residency V3 solver.

## Hardware Targets

TomoAnchor V3 can run on any CUDA-capable NVIDIA GPU that has enough memory for the selected problem size.
The same code path is intended for RTX laptop GPUs, workstation GPUs such as RTX A5000, and data-center GPUs
such as H100. Memory capacity still matters: use small debug grids on 8 GB laptop GPUs and larger z-sharded
jobs on A5000/H100 systems.

## Required Software

- Windows 10/11 or Linux.
- NVIDIA driver compatible with CUDA 12.
- Anaconda or Miniconda.
- Git.
- Python 3.10 through the conda environment.
- TIGRE from conda channel `ccpi`. Do not install the unrelated PyPI package named `tigre`.
- CuPy from conda-forge as `cupy=13.4.1` together with `numpy=1.26.4`.

For strict `device_tigre` residency you also need native build tools:

- CUDA Toolkit with `nvcc`.
- Windows: Microsoft Visual Studio Build Tools 2022, including "Desktop development with C++".
- Linux: GCC/G++ compatible with your CUDA Toolkit.
- Cython.

`staged_tigre` does not require compiling the native bridge. `device_tigre_hybrid`, `device_tigre_streamed`, and `device_tigre_resident` do.

## Clone

```powershell
git clone https://github.com/alidarbandi/TomoAnchor-V3.git
cd "TomoAnchor-V3"
```

## Create The Environment

Recommended new environment:

```powershell
conda env create -f environment.v3.yml
conda activate tomoanchor-v3
```

If you are using the existing local environment:

```powershell
conda activate tomogram-recon
conda install -c ccpi -c nvidia -c conda-forge tigre=2.6 cython cupy=13.4.1 numpy=1.26.4
```

Check the core imports:

```powershell
python -c "import numpy, cupy, tigre; print('TomoAnchor V3 dependencies OK')"
```

## Launch The GUI

```powershell
python mbir.py
```

The root launcher re-enters the `tomogram-recon` environment when that local environment exists. If you use
`tomoanchor-v3`, activate it first and then run the same command.

## Run V3 From CLI

Small debug example:

```powershell
python tomoanchor_gpu_v3.py --config tv_mbir_ct_recon/examples/zsharded_admm_debug_small.yaml --run-mbir
```

Workstation example:

```powershell
python tomoanchor_gpu_v3.py --config tv_mbir_ct_recon/examples/zsharded_admm_a5000.yaml --run-mbir --gpus 0 --v3-residency auto
```

Multi-GPU/H100 example:

```powershell
python tomoanchor_gpu_v3.py --config tv_mbir_ct_recon/examples/zsharded_admm_h100.yaml --run-mbir --gpus 0,1 --z-shards auto
```

## Build Strict `device_tigre`

`device_tigre` is a native CuPy device-pointer bridge into TIGRE CUDA kernels. Build it once per machine and
per Python environment.

Fetch the TIGRE source checkout used only for building:

```powershell
git clone https://github.com/CERN/TIGRE.git tools/TIGRE
```

Run the native build preflight:

```powershell
python tools/build_tigre_device_backend.py --preflight-only
```

If the preflight passes, build and install the bridge modules into the active environment:

```powershell
python tools/build_tigre_device_backend.py --tigre-source tools/TIGRE
```

Verify that TomoAnchor can see the bridge:

```powershell
python -c "import sys; sys.path.insert(0, 'tv_mbir_ct_recon'); from src.tigre_device_backend import device_tigre_backend_info; print(device_tigre_backend_info())"
```

Then run strict residency:

```powershell
python tomoanchor_gpu_v3.py --config tv_mbir_ct_recon/examples/zsharded_admm_debug_small.yaml --run-mbir --solver tigre_zsharded_admm_gmres --v3-residency auto --require-strict-gpu-residency
```

## Windows Notes

Install these before building `device_tigre`:

1. NVIDIA CUDA Toolkit 12.x from NVIDIA.
2. Microsoft Visual Studio Build Tools 2022.
3. The C++ workload in Visual Studio Installer.

Open "Developer PowerShell for VS 2022", activate the conda environment, and run:

```powershell
python tools/build_tigre_device_backend.py --preflight-only
python tools/build_tigre_device_backend.py --tigre-source tools/TIGRE
```

If preflight says `nvcc` is missing, CUDA Toolkit is not on `CUDA_PATH`/`PATH`. If it says `cl.exe` is missing,
use the Developer PowerShell or install the C++ Build Tools.

## Linux And Cluster Notes

Typical module-based cluster setup:

```bash
module load cuda/12
module load gcc
conda activate tomoanchor-v3
python tools/build_tigre_device_backend.py --preflight-only
python tools/build_tigre_device_backend.py --tigre-source tools/TIGRE
```

Use the templates under `cluster_templates/` and the example configs under `tv_mbir_ct_recon/examples/` as
starting points for A5000/H100 jobs.

## Residency Modes

- `staged_tigre`: Uses stock TIGRE Python wrappers. Preserves TIGRE physics, but is not strict native device-pointer residency.
- `device_tigre_hybrid`: Uses the native CuPy device-pointer bridge with host-canonical GMRES state plus VRAM-aware shard/projection caching. Old `device_tigre` configs map here.
- `device_tigre_streamed`: Legacy one-active-shard native fallback.
- `device_tigre_resident`: Full CuPy solver residency, only when the planner proves it fits.
- `auto`: Chooses the safest available resident/hybrid/streamed/staged strategy and fails closed when strict residency is required.

## Validation

Run the focused V3 tests:

```powershell
python -m pytest tv_mbir_ct_recon/tests/test_v3_zsharded_math.py -q
```

Optional broader checks:

```powershell
python tv_mbir_ct_recon/app.py --self-test
python -m pytest tv_mbir_ct_recon/tests -q
```

## Common Problems

- `No module named tomoanchor_tigre_device_ax`: Build `device_tigre` with `tools/build_tigre_device_backend.py`.
- `CUDA Toolkit with nvcc was not found`: Install CUDA Toolkit or activate an environment that provides `nvcc`.
- `MSVC cl.exe was not found`: Use Developer PowerShell for VS 2022 or install Visual Studio Build Tools.
- `TIGRE import failed`: Install `tigre=2.6` from conda channel `ccpi`.
- CUDA out of memory: reduce volume size, use more z-shards, lower projection batch size, or move from laptop RTX to A5000/H100.
