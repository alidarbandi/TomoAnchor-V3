$ErrorActionPreference = "Stop"

# Run from the repository root after activating the TomoAnchor V3 environment.
$env:TOMOANCHOR_CLUSTER_MODE = "1"
$env:CUDA_VISIBLE_DEVICES = "0,1"

python .\tomoanchor_gpu_v3.py `
  --config .\tv_mbir_ct_recon\examples\zsharded_admm_a5000.yaml `
  --solver tigre_zsharded_admm_gmres `
  --z-shards 4 `
  --v3-residency staged_tigre `
  --projection-batch-size 16 `
  --gpus 0,1 `
  --cluster-mode
