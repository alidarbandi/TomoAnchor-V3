# TomoAnchor V3 Environment Setup

This guide describes the supported environment for TomoAnchor-V3, including the packages needed for V3 z-sharded TIGRE ADMM-GMRES, `device_tigre_hybrid`, GUI use, tests, and the native TIGRE device-pointer bridge.

## System Requirements

- Windows 10/11, Linux workstation, or an Alliance Canada GPU node.
- NVIDIA GPU and a recent NVIDIA driver for GPU reconstruction.
- Conda, Mambaforge, or Micromamba.
- Git.
- C/C++ build tools for the native bridge:
  - Windows: Visual Studio Build Tools with C++ workload.
  - Linux/HPC: GCC/G++, Python headers, and CUDA compiler tools.
- CUDA 12-compatible runtime/toolchain for the recommended V3 environment.

The `staged_tigre` mode can run without compiling the native bridge. `device_tigre_hybrid`, `device_tigre_streamed`, and `device_tigre_resident` require CuPy plus the native bridge modules.

## Create The Recommended V3 Environment

From the repository root:

```powershell
micromamba create -f environment.v3.yml
micromamba activate tomoanchor-v3
```

With Conda or Mamba:

```bash
conda env create -f environment.v3.yml
conda activate tomoanchor-v3
```

The canonical V3 environment installs:

- `python=3.10`
- `numpy=1.26.4`
- `scipy`
- `pandas`
- `tifffile`
- `matplotlib`
- `pyyaml`
- `scikit-image`
- `cython`
- `pyqt`
- `pytest`
- `tigre=2.6` from the `ccpi` channel
- `cupy=13.4.1` from `conda-forge`
- `cuda-nvcc`

The channel order in `environment.v3.yml` is:

```yaml
channels:
  - ccpi
  - nvidia
  - conda-forge
  - defaults
```

Do not install the unrelated PyPI package named `tigre`; TomoAnchor expects CERN/TIGRE from conda. Keep `numpy=1.26.4` with `cupy=13.4.1` for the current Windows `tigre=2.6` stack because NumPy 2.x breaks the shipped TIGRE extension ABI.

## Verify The Base Environment

Run:

```powershell
python mbir.py --self-test
python -c "import tigre, cupy; print('TIGRE and CuPy import OK')"
python -m pytest tv_mbir_ct_recon/tests/test_v3_zsharded_math.py -q
```

Expected baseline:

- `python mbir.py --self-test` passes.
- TIGRE imports successfully.
- Focused V3 tests pass, with optional GPU/native tests skipped if the local GPU stack is unavailable.

## Build The Native `device_tigre` Bridge

The V3 native modes need these importable modules:

- `tomoanchor_tigre_device_ax`
- `tomoanchor_tigre_device_atb`

First run the preflight:

```powershell
python tools/build_tigre_device_backend.py --preflight-only --tigre-source tools/TIGRE
```

Then build and install:

```powershell
python tools/build_tigre_device_backend.py --tigre-source tools/TIGRE
```

Verify:

```powershell
python -c "import sys; sys.path.insert(0, 'tv_mbir_ct_recon'); from src.tigre_device_backend import device_tigre_backend_info; print(device_tigre_backend_info())"
```

The result should report that the native TIGRE device-pointer bridge is available.

## Run V3

Workstation auto hybrid example:

```powershell
python tomoanchor_gpu_v3.py --config tv_mbir_ct_recon/examples/zsharded_admm_a5000.yaml --solver tigre_zsharded_admm_gmres --v3-residency auto --gpus 0 --run-mbir
```

H100/cluster auto hybrid example:

```bash
python tomoanchor_gpu_v3.py --config tv_mbir_ct_recon/examples/zsharded_admm_h100.yaml --solver tigre_zsharded_admm_gmres --v3-residency auto --gpus auto --cluster-mode
```

Legacy streamed native fallback:

```powershell
python tomoanchor_gpu_v3.py --config tv_mbir_ct_recon/examples/zsharded_admm_a5000.yaml --solver tigre_zsharded_admm_gmres --v3-residency device_tigre_streamed --require-strict-gpu-residency --run-mbir
```

Forced full resident mode:

```powershell
python tomoanchor_gpu_v3.py --config tv_mbir_ct_recon/examples/zsharded_admm_h100.yaml --solver tigre_zsharded_admm_gmres --v3-residency device_tigre_resident --v3-require-full-solver-residency --require-strict-gpu-residency --run-mbir
```

## V3 Runtime Modes

- `auto`: chooses the safest available strategy from the memory planner.
- `staged_tigre`: stock TIGRE NumPy-wrapper fallback; no native device-pointer bridge required.
- `device_tigre_hybrid`: production native bridge mode with host-canonical GMRES state and VRAM-aware GPU caching.
- `device_tigre_streamed`: legacy one-active-shard native fallback.
- `device_tigre_resident`: full CuPy-resident solver state, used only when the planner proves it fits.

Old configs using `residency_mode: device_tigre` are interpreted as `device_tigre_hybrid`.

## Tests

Run the required validation suite from the recommended environment:

```powershell
python mbir.py --self-test
python -m pytest tv_mbir_ct_recon/tests/test_v3_zsharded_math.py -q
python -m pytest tv_mbir_ct_recon/tests -q
```

Optional native/CUDA smoke tests skip cleanly when TIGRE, CuPy, or the native bridge is unavailable.

## Troubleshooting

- `No module named tomoanchor_tigre_device_ax`: build the native bridge with `tools/build_tigre_device_backend.py`.
- TIGRE import fails: recreate the environment from `environment.v3.yml` and confirm `tigre=2.6` came from `ccpi`.
- CuPy import fails: confirm the NVIDIA driver is installed and compatible with the conda `cupy=13.4.1` stack in `environment.v3.yml`.
- CUDA out of memory in V3: keep `--v3-residency auto`, increase `shard_count`, lower `projection_window_views`, lower `projection_batch_size`, or use `device_tigre_streamed`.
- Host RAM pressure in V3: lower `gmres_restart`, lower test iteration counts, use a host with more RAM, or reduce the reconstruction grid/ROI.
- GUI import fails: confirm `pyqt` is installed in the active environment.

## Legacy Environment

`tv_mbir_ct_recon/environment.yml` defines the older `tomogram-recon` environment. It is useful for staged TIGRE and GUI work, but the recommended V3 hybrid/native setup is `environment.v3.yml` because it includes `cython`, `cuda-nvcc`, and a validated conda-managed CuPy/TIGRE pairing.
