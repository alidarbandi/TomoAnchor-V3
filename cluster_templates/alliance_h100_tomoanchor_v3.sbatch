#!/bin/bash
#SBATCH --job-name=tomoanchor-v3
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --output=tomoanchor_v3_%j.out

set -euo pipefail

# Adapt these module names to the active Alliance cluster image.
module load StdEnv/2023 || true
module load cuda || true

# Example:
# conda activate tomoanchor-v3
export TOMOANCHOR_CLUSTER_MODE=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

python tomoanchor_gpu_v3.py \
  --config tv_mbir_ct_recon/examples/zsharded_admm_h100.yaml \
  --solver tigre_zsharded_admm_gmres \
  --z-shards auto \
  --v3-residency staged_tigre \
  --projection-batch-size 64 \
  --gpus auto \
  --cluster-mode
