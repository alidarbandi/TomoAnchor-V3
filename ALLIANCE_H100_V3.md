# TomoAnchor V3 On Alliance H100 Clusters

This note is for headless V3 ADMM-GMRES jobs on Alliance Canada H100 nodes.
Use the hybrid files when you want V3 residency `device_tigre_hybrid`; use the
resident files only when you intentionally want strict full solver residency.

## Files

- Hybrid config: `tv_mbir_ct_recon/examples/zsharded_admm_alliance_h100_hybrid.yaml`
- Hybrid Slurm script: `cluster_templates/alliance_h100_v3_hybrid.sbatch`
- Full-resident config: `tv_mbir_ct_recon/examples/zsharded_admm_alliance_h100_resident.yaml`
- Full-resident Slurm script: `cluster_templates/alliance_h100_v3_resident.sbatch`
- Entry point: `tomoanchor_gpu_v3.py`

## Environment Setup

On the cluster login node, create or activate an environment that can import
`numpy`, `scipy`, `pandas`, `tifffile`, `matplotlib`, `yaml`, `skimage`,
`cupy`, `tigre`, and the native bridge modules:

```bash
module purge
module load StdEnv/2023
module load python/3.12
module load cuda

virtualenv --no-download ~/venvs/tomoanchor-v3
source ~/venvs/tomoanchor-v3/bin/activate
pip install --no-index --upgrade pip setuptools wheel
pip install --no-index numpy scipy pandas tifffile matplotlib pyyaml scikit-image cython pytest
```

CuPy, CERN/TIGRE, and the native `device_tigre` bridge are the critical pieces.
Do not install the unrelated PyPI package named `tigre`; TomoAnchor expects
CERN/TIGRE. If your site image does not provide TIGRE as a module or wheel, use
the existing project instructions in `ENVIRONMENT_SETUP.md` / `INSTALLATION.md`
to create a compatible environment or container.

From the repository root, verify imports:

```bash
python -c "import numpy, scipy, pandas, tifffile, matplotlib, yaml, skimage; print('base packages ok')"
python -c "import cupy as cp; print('cupy ok; devices', cp.cuda.runtime.getDeviceCount())"
python -c "import tigre; print('CERN TIGRE ok')"
python -c "import sys; sys.path.insert(0, 'tv_mbir_ct_recon'); from src.tigre_device_backend import device_tigre_backend_info; print(device_tigre_backend_info())"
```

Build the native bridge once per environment if the final command says it is
unavailable:

```bash
python tools/build_tigre_device_backend.py --preflight-only --tigre-source tools/TIGRE
python tools/build_tigre_device_backend.py --tigre-source tools/TIGRE
```

## Configure The Run

For your intended V3 hybrid run, edit
`tv_mbir_ct_recon/examples/zsharded_admm_alliance_h100_hybrid.yaml`:

- Set `input.projection_folder`, `flat_folder`, `dark_folder`, and
  `metadata_path`.
- Set `input.output_folder` to a writable high-throughput path, usually under
  `/scratch/$USER`.
- Fill geometry values if they are not available from metadata.
- Keep `mbir.solver: tigre_zsharded_admm_gmres`.
- Keep `zsharded_admm.residency_mode: device_tigre_hybrid`.
- Keep `zsharded_admm.require_strict_gpu_residency: true`.
- Keep `zsharded_admm.require_full_solver_residency: false`.
- Start with `zsharded_admm.gmres_restart: 2`.
- For a 4xH100 node, start with `zsharded_admm.shard_count: 4`.

Hybrid keeps the ADMM-GMRES solver state host-canonical while using the native
TIGRE device-pointer bridge for GPU projection/backprojection work and VRAM-aware
projection/vector caching. If the native bridge is missing, the strict setting
fails the job instead of silently falling back to `staged_tigre`.

Only use `zsharded_admm_alliance_h100_resident.yaml` and
`alliance_h100_v3_resident.sbatch` when you want `device_tigre_resident` and are
comfortable failing closed if the full solver state does not fit in H100 VRAM.

## Submit

Edit the account line in `cluster_templates/alliance_h100_v3_hybrid.sbatch`:

```bash
#SBATCH --account=def-yourpi
```

Submit from the repository root:

```bash
sbatch cluster_templates/alliance_h100_v3_hybrid.sbatch
```

Useful overrides:

```bash
TOMOANCHOR_CONFIG=/path/to/config.yaml \
TOMOANCHOR_VENV=$HOME/venvs/tomoanchor-v3/bin/activate \
TOMOANCHOR_Z_SHARDS=4 \
TOMOANCHOR_CHECKPOINT_EVERY=5 \
TOMOANCHOR_PREVIEW_EVERY=1 \
TOMOANCHOR_METRICS_EVERY=1 \
sbatch cluster_templates/alliance_h100_v3_hybrid.sbatch
```

## Monitor A Running Job

Find the run folder from the Slurm output:

```bash
tail -f tomoanchor_v3_hybrid_<jobid>.out
```

Then watch these files:

```bash
tail -f <run_folder>/log.txt
tail -f <run_folder>/metrics/metrics.csv
cat <run_folder>/metrics/live_status.json
cat <run_folder>/mbir/live_status.json
cat <run_folder>/mbir/checkpoint_status.json
```

Live outputs written during V3 runs:

- `metrics/metrics.csv`: flushed on `zsharded_admm.metrics_every`.
- `metrics/*.png`: refreshed metric plots when metrics are flushed.
- `metrics/live_status.json`: latest metrics event summary.
- `mbir/mbir_live_preview.png`, `.tif`, `.npy`: latest 2D preview slice,
  flushed on `zsharded_admm.preview_every`.
- `mbir/iteration_snapshots/previews/`: numbered 2D preview history.
- `mbir/mbir_checkpoint_latest.npy`: latest full 3D checkpoint volume,
  flushed on `zsharded_admm.checkpoint_every`.
- `mbir/mbir_final_volume.npy`: rolling latest checkpoint during the run, then
  overwritten by the final reconstruction at completion.
- `mbir/checkpoint_status.json`: latest full-volume checkpoint summary.

Full 3D checkpoints are large. For a 1010 cubed float32 volume, each checkpoint
is about 3.8 GiB, so use `checkpoint_every: 5` or larger unless you have a
specific reason to write every iteration.
