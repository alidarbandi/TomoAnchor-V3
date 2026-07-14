# TomoAnchor V3 GPU Based

TomoAnchor V3 is a Zeiss Versa cone-beam CT reconstruction application with a desktop GUI, YAML/CLI workflows, TIGRE FDK/MBIR support, fast anchor-guided MBIR-lite, the V2 GPU-resident PDHG solver path, and a new TIGRE-physics z-sharded ADMM-GMRES solver.

The root launchers are `mbir.py`, `tomoanchor_gpu_pdhg.py`, and `tomoanchor_gpu_v3.py`. The implementation lives under `tv_mbir_ct_recon/`.

For setup instructions, CUDA/TIGRE requirements, packages, and `device_tigre` build steps, see [ENVIRONMENT_SETUP.md](ENVIRONMENT_SETUP.md) and [INSTALLATION.md](INSTALLATION.md). For Alliance Canada H100 jobs using strict V3 full GPU residency, see [ALLIANCE_H100_V3.md](ALLIANCE_H100_V3.md).

## What Is Included

- Zeiss TIFF projection, flat/reference, dark, and metadata CSV loading.
- Flat/dark correction, negative-log conversion, crop, binning, flips, drift correction, and center search.
- TIGRE FDK reconstruction and FDK filter sweeps.
- Legacy TV-MBIR solvers: `auto`, `admm`, `pdhg_low_memory`, and `streaming_subset_tv`.
- New V2 solver: `pdhg_gpu_resident`.
- New V3 solver: `tigre_zsharded_admm_gmres`.
- Fast anchor-guided workflow with FDK sweep, conservative TV prior, confidence map, MBIR-lite, and held-out QC reports.
- GUI panels for validation, progress, metrics, device monitor, preview slices, and tomogram inspection.
- Headless cluster entry point for GPU-resident PDHG: `tomoanchor_gpu_pdhg.py`.
- Headless cluster entry point for V3 TIGRE z-sharded ADMM-GMRES: `tomoanchor_gpu_v3.py`.
- Slurm examples under `tv_mbir_ct_recon/examples/slurm/`.

## V3 TIGRE Z-Sharded ADMM-GMRES

Use `mbir.solver: tigre_zsharded_admm_gmres` for the V3 solver. V3 returns to TIGRE reconstruction physics: forward projection uses TIGRE `Ax`, and backprojection uses TIGRE matched `Atb`. Because that pair may be unmatched numerically, the ADMM x-update uses restarted GMRES rather than CG.

V3 splits the volume only along z. It never reconstructs slabs independently. Each matvec computes the global projection first:

```text
y = sum_s A_s x_s
out_s = B_s W^2 y + rho (G^T G x)_s
```

Residency modes:

- `staged_tigre`: stock TIGRE NumPy-wrapper fallback. It preserves TIGRE physics but is not strict native device-pointer residency.
- `device_tigre_hybrid`: production native bridge mode. ADMM-GMRES solver vectors remain host-canonical NumPy shards while the current TIGRE input vector, projection windows/stacks, and reusable work buffers live on GPU according to the V3 memory plan.
- `device_tigre_streamed`: legacy one-active-shard native bridge fallback for the lowest VRAM footprint.
- `device_tigre_resident`: full CuPy-resident backend. It is selected only when the planner proves the whole ADMM-GMRES state fits safely.
- `auto`: chooses resident, hybrid full-current-vector, hybrid shard-group, streamed, or staged fallback according to native bridge availability and the memory plan. Old `device_tigre` configs are interpreted as `device_tigre_hybrid`.

Local example:

```powershell
python tomoanchor_gpu_v3.py --config tv_mbir_ct_recon/examples/zsharded_admm_a5000.yaml --solver tigre_zsharded_admm_gmres --gpus 0,1
```

Cluster example:

```powershell
sbatch cluster_templates/alliance_h100_tomoanchor_v3.sbatch
# Explicit H100 hybrid variant:
sbatch cluster_templates/alliance_h100_v3_hybrid.sbatch
# Strict full-residency H100 variant:
sbatch cluster_templates/alliance_h100_v3_resident.sbatch
```

## Current GPU-Resident Solver Status

`pdhg_gpu_resident` keeps the main solver state on the selected NVIDIA GPU during the PDHG loop. It keeps the volume, extrapolated volume, previous volume, gradient buffer, TV duals, projection data duals, measured projections, and projection batches on device.

Important implementation notes:

- Default resident projector backend: `matched_voxel`.
- ASTRA is intentionally rejected for production resident PDHG because its 3-D CUDA FP/BP pair failed strict matched-adjoint checks.
- LEAP/PyTorch support is present as an experimental backend and should only be used when its adjointness guard passes.
- The legacy TIGRE Python path stages NumPy arrays through host memory and is not labeled true resident.
- Current resident multi-GPU support is not a pooled-memory solver. For full memory pooling across two GPUs, volume-sharded resident PDHG still needs to be implemented.

## Hardware Requirements

Minimum for GUI and tests:

- Windows or Linux.
- Python 3.10.
- 16 GB system RAM or more.

Recommended for reconstruction:

- NVIDIA GPU with a working driver.
- CUDA 12 compatible runtime for the resident GPU path.
- 24 GB+ VRAM for large MBIR tests.
- Large system RAM for full-resolution V3 ADMM-GMRES because hybrid and streamed modes keep GMRES/TV solver vectors host-canonical. Reduce `gmres_restart` when host RAM is tight.

### V3 memory tuning

If VRAM is low, use `residency_mode: auto`, increase `shard_count`, reduce `projection_window_views` or `projection_batch_size`, and avoid forcing `device_tigre_resident`.

If host RAM is low, reduce `gmres_restart`, reduce `gmres_max_iterations` for testing, use a host with more RAM, or reduce the reconstruction grid/ROI.

On H100-class GPUs, `auto` may cache the full current vector and full projection stack. Full solver residency is still used only when all ADMM-GMRES state fits with the configured safety margin.

## Core Python Packages

Core application:

- `numpy`
- `scipy`
- `pandas`
- `tifffile`
- `matplotlib`
- `PyYAML`
- `scikit-image`
- `PyQt5` or `PySide6`
- `pytest`
- `CERN/TIGRE` from conda channel `ccpi`

GPU-resident PDHG:

- `cupy=13.4.1`
- NVIDIA CUDA driver/runtime compatible with the installed CuPy package

Optional experimental LEAP backend:

- CUDA-enabled PyTorch
- LLNL LEAP with `leapctype` / `leaptorch` CUDA support

Do not install the unrelated PyPI package named `tigre`; use CERN/TIGRE from conda.

## Environment Setup

Install Miniconda or Anaconda first. Then from the repository root:

```powershell
conda env create -f environment.v3.yml
conda activate tomoanchor-v3
```

Do not install the unrelated PyPI package named `tigre`; use CERN/TIGRE from conda channel `ccpi`.

`environment.v3.yml` already installs the validated Windows CuPy/TIGRE pairing for V3 use. Keep `cupy=13.4.1` with `numpy=1.26.4`; newer `cupy-cuda12x` pip wheels can upgrade NumPy to 2.x and break the `ccpi` TIGRE build.

For optional LEAP/PyTorch experiments, install CUDA PyTorch in the same environment:

```powershell
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

Then install LEAP according to your local LEAP build instructions. LEAP is not required for the default `matched_voxel` resident backend.

## Verify The Install

Run the self-test:

```powershell
python mbir.py --self-test
```

On this workspace you can also use the local Windows launcher:

```powershell
.\run_tomoanchor_v3.ps1 -SelfTest
```

Expected output includes:

```text
Self-test passed.
TIGRE available: True
```

Run the non-GPU test suite:

```powershell
python -m pytest tv_mbir_ct_recon/tests -q
```

GPU tests automatically skip when CUDA/CuPy is unavailable.

## Launch The GUI

From the repository root:

```powershell
python mbir.py
```

On this workspace the same launch is available through:

```powershell
.\run_tomoanchor_v3.ps1
```

or:

```powershell
python tv_mbir_ct_recon/app.py --gui
```

The GUI defaults to `pdhg_gpu_resident` in the MBIR solver panel. If you want the older TIGRE/ADMM path, select `auto` or `admm`.

## Standard CLI Examples

Preprocess only:

```powershell
python tv_mbir_ct_recon/app.py --config tv_mbir_ct_recon/examples/sample_config.yaml --preprocess-only
```

Run FDK:

```powershell
python tv_mbir_ct_recon/app.py --config tv_mbir_ct_recon/examples/sample_config.yaml --run-fdk
```

Run MBIR:

```powershell
python tv_mbir_ct_recon/app.py --config tv_mbir_ct_recon/examples/sample_config.yaml --run-mbir
```

Run headless GPU-resident PDHG:

```powershell
python tomoanchor_gpu_pdhg.py --config tv_mbir_ct_recon/examples/gpu_pdhg_config.yaml --gpus auto --batch-views auto
```

## Fast Anchor-Guided Workflow

Run the complete fast workflow:

```powershell
python tv_mbir_ct_recon/app.py --config tv_mbir_ct_recon/examples/fast_recon_config.yaml --run-fast
```

Resume individual fast stages:

```powershell
python tv_mbir_ct_recon/app.py --config tv_mbir_ct_recon/examples/fast_recon_config.yaml --run-fdk-sweep
python tv_mbir_ct_recon/app.py --config tv_mbir_ct_recon/examples/fast_recon_config.yaml --make-prior --fast-run-folder output/run_YYYYMMDD_HHMMSS
python tv_mbir_ct_recon/app.py --config tv_mbir_ct_recon/examples/fast_recon_config.yaml --run-mbir-lite --fast-run-folder output/run_YYYYMMDD_HHMMSS
python tv_mbir_ct_recon/app.py --config tv_mbir_ct_recon/examples/fast_recon_config.yaml --run-fast-qc --fast-run-folder output/run_YYYYMMDD_HHMMSS
```

## Suggested GUI Workflow

1. Select projection, flat/reference, dark, metadata CSV, and output folders.
2. Load and validate metadata.
3. Preview raw and preprocessed images.
4. Enter geometry and detector/volume sizes.
5. Run FDK first and inspect orientation, center, angle sign, and voxel size.
6. Run MBIR.
7. Watch Progress, Metrics, Device Monitor, and MBIR Preview.
8. Inspect saved outputs in the timestamped run folder.

## GPU-Resident MBIR Memory Tips

For `pdhg_gpu_resident`, the legacy Memory mode, Projection batch size, Ordered subsets, ADMM iterations, and CG settings are hidden because they are not used by the resident solver.

Primary resident controls:

- `GPU PDHG iterations`
- `GPU PDHG batch views`
- `PDHG TV dual dtype`
- `GPU PDHG step safety`
- `GPU PDHG power iterations`
- `GPU PDHG checkpoint every`
- `GPU PDHG preview every`
- `GPU PDHG memory safety`

If resident PDHG runs out of VRAM:

1. Keep `PDHG TV dual dtype = float16`.
2. Lower `GPU PDHG batch views`: try `auto`, `32`, `16`, `8`, `4`, then `1`.
3. Reduce `Nz`, `Ny`, `Nx`, crop the ROI, or use `MBIR extra binning Y/X = 2`.
4. Use `existing_fdk` or `zeros` initialization if FDK initialization is too large.
5. Use a larger-memory GPU for full-resolution runs.

Do not raise `GPU PDHG memory safety` to force a run that exceeds total VRAM. That only weakens the safety check.

## Typical Data Layout

```text
dataset/
  projections/
    proj_000001.tif
    proj_000002.tif
  reference/
    reference_001.tif
  dark/
    dark_001.tif
  metadata/
    projection_geometry.csv
```

The metadata CSV should include a projection filename column and an angle column. Optional radian-angle and drift-shift columns are supported.

## Outputs

TomoAnchor writes timestamped run folders under the configured output folder:

```text
output/run_YYYYMMDD_HHMMSS/
  preprocessing/
  alignment/
  fdk/
  mbir/
  metrics/
  fast_recon/
    anchors/
    fdk_sweep/
    prior/
    mbir_lite/
    qc/
```

Large CT datasets, TIFF stacks, `.npy` volumes, `.npz` bundles, HDF5 files, local run folders, logs, and raw data folders are intentionally ignored by git.

## Repository Layout

```text
.
|-- mbir.py
|-- tomoanchor_gpu_pdhg.py
|-- config.mbir.yaml
|-- tools/
|-- tv_mbir_ct_recon/
|   |-- app.py
|   |-- environment.yml
|   |-- requirements.txt
|   |-- examples/
|   |-- src/
|   `-- tests/
`-- README.md
```

## Useful Commands

Run self-test:

```powershell
python mbir.py --self-test
```

Run focused GPU-resident tests:

```powershell
python -m pytest tv_mbir_ct_recon/tests/test_gpu_resident_pdhg.py tv_mbir_ct_recon/tests/test_gpu_projector_matched.py -q
```

Run all tests:

```powershell
python -m pytest tv_mbir_ct_recon/tests -q
```

## Notes For Developers

- GUI help is embedded in `tv_mbir_ct_recon/src/gui/help_manual.py`.
- GUI controls are defined in `tv_mbir_ct_recon/src/gui/main_window.py`.
- Resident PDHG core is in `tv_mbir_ct_recon/src/gpu_pdhg_resident.py`.
- Resident memory planning is in `tv_mbir_ct_recon/src/gpu_pdhg_memory.py`.
- The matched resident projector is in `tv_mbir_ct_recon/src/gpu_projector_matched.py`.

Before pushing changes, run:

```powershell
python mbir.py --self-test
python -m pytest tv_mbir_ct_recon/tests -q
```
