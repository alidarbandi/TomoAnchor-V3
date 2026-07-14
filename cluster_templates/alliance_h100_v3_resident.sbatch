#!/bin/bash
#SBATCH --job-name=tomoanchor-v3-resident
#SBATCH --account=def-yourpi
#SBATCH --nodes=1
#SBATCH --gpus-per-node=h100:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=240G
#SBATCH --time=24:00:00
#SBATCH --output=tomoanchor_v3_resident_%j.out
#SBATCH --error=tomoanchor_v3_resident_%j.err

set -euo pipefail

# Alliance clusters use site modules. Adjust versions with `module spider`
# on your target cluster if these defaults are not available.
module purge
module load StdEnv/2023 || true
module load python/3.12 || module load python || true
module load cuda || true

REPO_DIR="${TOMOANCHOR_REPO:-$SLURM_SUBMIT_DIR}"
CONFIG="${TOMOANCHOR_CONFIG:-$REPO_DIR/tv_mbir_ct_recon/examples/zsharded_admm_alliance_h100_resident.yaml}"
VENV_ACTIVATE="${TOMOANCHOR_VENV:-$HOME/venvs/tomoanchor-v3/bin/activate}"
Z_SHARDS="${TOMOANCHOR_Z_SHARDS:-4}"
CHECKPOINT_EVERY="${TOMOANCHOR_CHECKPOINT_EVERY:-5}"
PREVIEW_EVERY="${TOMOANCHOR_PREVIEW_EVERY:-1}"
METRICS_EVERY="${TOMOANCHOR_METRICS_EVERY:-1}"
SCRATCH_ROOT="${SLURM_TMPDIR:-/tmp}"

cd "$REPO_DIR"

if [[ ! -f "$VENV_ACTIVATE" ]]; then
  echo "Missing virtual environment activation script: $VENV_ACTIVATE" >&2
  echo "Create it first, or submit with TOMOANCHOR_VENV=/path/to/venv/bin/activate." >&2
  exit 2
fi
source "$VENV_ACTIVATE"

export PYTHONUNBUFFERED=1
export MPLBACKEND=Agg
export TOMOANCHOR_CLUSTER_MODE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export NUMEXPR_NUM_THREADS="$OMP_NUM_THREADS"

echo "Job ID: ${SLURM_JOB_ID:-unknown}"
echo "Node list: ${SLURM_NODELIST:-unknown}"
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-unset}"
echo "Config: $CONFIG"
echo "Repo: $REPO_DIR"
python - <<'PY'
import sys
print("Python:", sys.executable)
try:
    import cupy as cp
    print("CuPy:", cp.__version__, "visible devices:", cp.cuda.runtime.getDeviceCount())
except Exception as exc:
    print("CuPy check failed:", exc)
PY
nvidia-smi || true

srun python -u tomoanchor_gpu_v3.py \
  --config "$CONFIG" \
  --solver tigre_zsharded_admm_gmres \
  --gpus auto \
  --z-shards "$Z_SHARDS" \
  --v3-residency device_tigre_resident \
  --v3-require-full-solver-residency \
  --require-strict-gpu-residency \
  --checkpoint-every "$CHECKPOINT_EVERY" \
  --preview-every "$PREVIEW_EVERY" \
  --metrics-every "$METRICS_EVERY" \
  --runtime-scratch-dir "$SCRATCH_ROOT/tomoanchor_v3_${SLURM_JOB_ID:-manual}" \
  --cluster-mode
