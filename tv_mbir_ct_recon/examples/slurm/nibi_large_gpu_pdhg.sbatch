#!/bin/bash
#SBATCH --job-name=tomoanchor-pdhg-large
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --mem=128G
#SBATCH --time=24:00:00
#SBATCH --output=tomoanchor_pdhg_%j.out
#SBATCH --error=tomoanchor_pdhg_%j.err

set -euo pipefail

module purge
# module load cuda/12
# source ~/miniconda3/etc/profile.d/conda.sh
# conda activate tomoanchor

python tomoanchor_gpu_pdhg.py \
  --config tv_mbir_ct_recon/examples/gpu_pdhg_config.yaml \
  --gpus auto \
  --batch-views 128 \
  --tv-dual-dtype float16 \
  --checkpoint-every 25 \
  --preview-every 10
