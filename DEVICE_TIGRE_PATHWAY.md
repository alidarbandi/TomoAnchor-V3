# TomoAnchor V3 `device_tigre` Pathway

This document explains the current TomoAnchor V3 `device_tigre` pathway in detail: what problem it solves, how z-sharding is represented, how the native TIGRE bridge is called, how the ADMM-GMRES solver uses the operator, and how memory is estimated.

The important summary is:

- V3 solves a globally coupled, z-sharded TIGRE-physics MBIR problem.
- `device_tigre_hybrid` is now the normal strict native bridge mode.
- In `device_tigre_hybrid`, ADMM-GMRES solver vectors stay host-resident as NumPy shards while the current TIGRE input vector, projection windows/stacks, and reusable work buffers are cached on GPU according to the memory plan.
- `device_tigre_streamed` preserves the old one-active-shard native behavior as a lowest-memory fallback.
- `device_tigre_resident` is the explicit full-CuPy mode that keeps all solver shards on the selected GPUs.
- V3 z-sharding is not independent slab reconstruction. Forward projections are summed across all z-shards before any backprojection is applied.

## Relevant Code Map

Main V3/device_tigre files:

- `tv_mbir_ct_recon/src/tigre_zsharded_operator.py`
  - Defines `ZShardedTigreOperator`.
  - Implements z-sharded forward projection, backprojection, normal operator calls, and `device_tigre` residency selection.

- `tv_mbir_ct_recon/src/tigre_device_backend.py`
  - Defines `DeviceTigreBackend`.
  - Loads native modules `tomoanchor_tigre_device_ax` and `tomoanchor_tigre_device_atb`.
  - Converts host arrays to CuPy arrays when needed.
  - Passes raw device pointers into native TIGRE CUDA kernels.

- `tv_mbir_ct_recon/src/admm_tigre_zsharded.py`
  - Defines `ZShardedTigreADMMGMRESReconstructor`.
  - Implements the ADMM outer loop and calls sharded GMRES for the x-update.

- `tv_mbir_ct_recon/src/gmres_sharded.py`
  - Defines restarted GMRES over `ShardedVolume` objects.

- `tv_mbir_ct_recon/src/sharded_array.py`
  - Defines `ShardedVolume`.
  - Holds a tuple of shard arrays plus the matching `VolumeShard` metadata.

- `tv_mbir_ct_recon/src/zshard_geometry.py`
  - Splits the global volume along z.
  - Computes per-shard geometry, including correct z-origin offsets.

- `tv_mbir_ct_recon/src/tv_sharded.py`
  - Implements sharded 3-D TV gradient, TV adjoint, shrinkage, and TV norm.

- `tv_mbir_ct_recon/src/zsharded_memory.py`
  - Estimates V3 host state, active GPU shard state, projection memory, and TIGRE scratch memory.

- `tools/build_tigre_device_backend.py`
  - Builds and installs the native bridge modules.

- `native/tigre_device/`
  - Contains native bridge/shim sources used to adapt TIGRE CUDA code for device-pointer operation.

## High-Level Purpose

The legacy TIGRE Python API normally moves NumPy arrays through host memory. That is fine for correctness, but it is not the strict native device-pointer path we wanted for V3. The `device_tigre` pathway provides a bridge from TomoAnchor arrays to TIGRE CUDA kernels using CuPy device pointers.

The main design goal is:

```text
Keep the reconstruction globally coupled,
split the volume along z,
and run native TIGRE Ax/Atb on one active shard at a time.
```

This gives a much smaller active GPU footprint than a full 1000-cubed volume resident on the GPU.

## Data Shape Conventions

TomoAnchor uses these public shapes:

```text
Projection stack: (n_views, detector_rows, detector_cols)
Volume:           (z, y, x)
Shard volume:     (local_z, y, x)
```

For a full volume:

```text
x = [x_0, x_1, ..., x_{S-1}]
```

where each `x_s` is one contiguous z-shard.

## Z-Shard Partitioning

`partition_volume_z()` splits the global volume only along z.

For global shape:

```text
(Nz, Ny, Nx)
```

and shard count `S`, each shard receives a z range:

```text
shard s: z = [z_start_s, z_stop_s)
local shape: (z_stop_s - z_start_s, Ny, Nx)
```

If the split is not even, the first shards get one extra slice.

Each shard is represented by `VolumeShard`:

```text
index
z_start
z_stop
global_volume_shape
gpu_id
```

### Per-Shard Geometry

Each z-shard is reconstructed with TIGRE using a geometry whose local volume size is the shard size. The z-origin must shift so that the local shard still represents the correct physical location in the global object.

Given:

```text
Nz_global = global z voxel count
Nz_shard  = shard z voxel count
z0        = shard starting z index
dz        = global z voxel size in mm
oz        = global origin offset in z
```

the shard z-origin is:

```text
oz_shard = oz + (z0 + (Nz_shard - 1)/2 - (Nz_global - 1)/2) * dz
```

This is implemented in `shard_geometry_params()`.

That formula is what lets TIGRE project each local shard as if it lived in the correct global z position.

## Residency Modes

V3 supports several residency modes.

### `staged_tigre`

This uses the normal stock TIGRE Python wrappers:

```text
NumPy shard -> stock tigre.Ax / tigre.Atb -> NumPy result
```

It preserves TIGRE physics, but it is not the native CuPy device-pointer pathway.

### `device_tigre_hybrid`

This is the normal strict native bridge mode. Old configs using `device_tigre` are interpreted as this mode.

Current behavior:

```text
ADMM-GMRES solver vectors: host NumPy ShardedVolume
TIGRE input vector:        cached on GPU during a normal/data-gradient call
Projection data/residuals: full stack or projection windows on GPU when safe
TIGRE kernel call:         native device-pointer bridge
Result:                    copied back to host NumPy shard/projection
```

This is the intended production A5000/H100-friendly mode. It does not keep all ADMM-GMRES state on GPU.

In this mode:

```python
operator.xp is numpy
operator._device_hybrid is True
```

### `device_tigre_streamed`

This is the legacy one-active-shard native bridge mode. It keeps solver vectors host-resident and streams one shard through the native bridge at a time. It now reuses projection residual uploads across shard backprojections and does not free CuPy pools per shard unless requested.

### `device_tigre_resident`

This is the explicit full-CuPy resident mode.

Current behavior:

```text
All solver shards are CuPy arrays.
GMRES/TV state stays on selected GPUs.
```

This should only be used when the whole V3 ADMM-GMRES state fits in aggregate VRAM.

In this mode:

```python
operator.xp is cupy
operator._device_streamed is False
```

### `auto`

`auto` uses the memory planner to choose full resident only when it fits, otherwise hybrid full-current-vector, hybrid shard-group, streamed native fallback, or `staged_tigre` when the native bridge is missing and strict residency is not required.

If `require_strict_gpu_residency: true`, missing native bridge support fails closed instead of silently falling back.

## Native Bridge Availability

The native bridge is available only when both modules import:

```text
tomoanchor_tigre_device_ax
tomoanchor_tigre_device_atb
```

`device_tigre_backend_info()` checks:

1. CuPy can import.
2. `tomoanchor_tigre_device_ax` can import.
3. `tomoanchor_tigre_device_atb` can import.

If any check fails, `device_tigre` reports a clear error and points to:

```powershell
python tools/build_tigre_device_backend.py --preflight-only
python tools/build_tigre_device_backend.py --tigre-source tools/TIGRE
```

## Native Bridge Call Flow

`DeviceTigreBackend` wraps the native modules.

### Forward Shard Call

The public method is:

```python
DeviceTigreBackend.forward_shard(volume, geo, angles, output_device_id=None)
```

It performs:

1. Deep-copy and prepare TIGRE geometry.
2. Run `geo.check_geo(angle_input)`.
3. Cast geometry to single precision.
4. Normalize angle array to contiguous `float32`.
5. Convert `volume` to contiguous CuPy `float32`.
6. Allocate output CuPy projection batch.
7. Call:

```python
ax_extension.ax_device(
    int(volume.data.ptr),
    int(out.data.ptr),
    tuple(volume.shape),
    geox,
    angle_array,
    "Siddon",
    geox.mode,
    gpuids,
)
```

The key point is that Python passes integer CUDA device pointers into the native bridge. The native module then calls TIGRE CUDA code without routing through the stock NumPy wrapper.

### Backprojection Shard Call

The public method is:

```python
DeviceTigreBackend.backproject_shard(projections, geo, angles, output_device_id=None)
```

It performs:

1. Deep-copy and prepare TIGRE geometry.
2. Convert `projections` to contiguous CuPy `float32`.
3. Allocate output CuPy local shard volume.
4. Call:

```python
atb_extension.atb_device(
    int(projections.data.ptr),
    int(out.data.ptr),
    tuple(projections.shape),
    geox,
    angle_array,
    "matched",
    geox.mode,
    gpuids,
)
```

This is the native matched TIGRE `Atb` path.

## Global Z-Sharded Projection Physics

The global volume is split into shards:

```text
x = [x_0, x_1, ..., x_{S-1}]
```

Each shard has its own TIGRE geometry because its z-origin differs:

```text
A_s = TIGRE forward projector for shard s
B_s = TIGRE matched backprojector for shard s
```

For a projection angle batch `I`, the global forward model is:

```text
A_I x = sum_s A_{s,I} x_s
```

This is the core reason V3 is globally coupled. It does not reconstruct slabs independently.

### Forward Sum Workflow

In `ZShardedTigreOperator.forward_sum()`:

1. Normalize the requested angle batch.
2. Allocate a projection accumulator:

```text
y_I = zeros(len(I), rows, cols)
```

3. For each shard `s`:

```text
y_I += A_{s,I} x_s
```

4. Return the summed global projection batch.

In streamed `device_tigre` mode:

```text
host x_s
  -> temporary CuPy upload
  -> native ax_device
  -> projection contribution on GPU
  -> add into GPU projection accumulator
  -> release temporary shard buffers
```

After all shards contribute, the projection batch is copied back to host.

### Backprojection Workflow

For a global projection residual or weighted projection batch `r_I`, each shard receives:

```text
z_s += B_{s,I} r_I
```

In `ZShardedTigreOperator.backproject_to_shards()`:

1. Normalize angle batch.
2. Validate projection batch shape.
3. For each shard `s`:

```text
local_update_s = B_{s,I} r_I
out_s += local_update_s
```

In streamed `device_tigre` mode:

```text
host r_I
  -> temporary CuPy upload
  -> native atb_device
  -> local shard volume on GPU
  -> copy local shard back to host
  -> add into host output shard
  -> release temporary GPU buffers
```

## Weighted Data Operator

Projection weights are optional.

If weights are absent:

```text
W = I
```

If weights are present, the code applies them in projection space. For squared weighting in normal/RHS calls:

```text
weighted_projection = W^2 y
```

`_apply_projection_weights(..., squared=True)` applies:

```text
y_weighted = y * w^2
```

where `w` may be a per-view vector or a full projection-shaped array.

## Objective Function

V3 is a TV-regularized MBIR solver with positivity:

```text
minimize_x  0.5 * || W (A x - b) ||_2^2
          + lambda * TV_epsilon(x)
          + I_{x >= 0}(x)
```

where:

```text
b       = measured projection stack after preprocessing
A       = global z-sharded TIGRE Ax operator
W       = optional projection weighting operator
lambda  = TV regularization strength
TV      = isotropic 3-D total variation
I       = indicator enforcing positivity
```

Because TIGRE `Ax` and matched `Atb` are not guaranteed to be a perfectly matched transpose pair numerically, V3 uses GMRES for the x-update rather than CG.

## Sharded TV Operator

The TV gradient is:

```text
G x = (Gx x, Gy x, Gz x)
```

For each voxel:

```text
Gx[z,y,x] = X[z,y,x+1] - X[z,y,x]
Gy[z,y,x] = X[z,y+1,x] - X[z,y,x]
Gz[z,y,x] = X[z+1,y,x] - X[z,y,x]
```

The important sharded detail is the z-boundary between adjacent shards.

If shard `s` ends at global z index `k` and shard `s+1` starts at `k+1`, then the last local z-gradient plane in shard `s` uses the first slice of shard `s+1`:

```text
Gz_s[last,:,:] = x_{s+1}[0,:,:] - x_s[last,:,:]
```

This is implemented in `gradient_sharded()`.

The adjoint `G^T` does the matching boundary accumulation in `gradient_adjoint_sharded()`. That preserves a consistent global TV operator across shard boundaries.

### Isotropic TV Norm

The smoothed isotropic TV norm is:

```text
TV_epsilon(x) = sum_i sqrt(gx_i^2 + gy_i^2 + gz_i^2 + epsilon^2)
```

The code computes this shard by shard and sums the scalar total.

### TV Shrinkage

ADMM shrinkage solves the d-update:

```text
d = shrink(Gx + u, lambda / rho)
```

For vector `q_i = (qx_i, qy_i, qz_i)` at each voxel:

```text
mag_i   = sqrt(qx_i^2 + qy_i^2 + qz_i^2)
scale_i = max(0, 1 - threshold / max(mag_i, 1e-12))
d_i     = scale_i * q_i
```

where:

```text
threshold = lambda / rho
```

## ADMM Formulation

Introduce an auxiliary TV variable:

```text
d = G x
```

Use scaled dual variable:

```text
u
```

The split problem is:

```text
minimize_x,d  0.5 * || W(Ax - b) ||_2^2 + lambda * ||d||_{2,1}
subject to    d = Gx
              x >= 0
```

The ADMM loop does:

1. x-update by GMRES.
2. positivity projection.
3. TV gradient.
4. d-update by isotropic shrinkage.
5. dual update.
6. metrics and convergence checks.

### x-Update

The x-update solves:

```text
(B W^2 A + rho G^T G) x
  = B W^2 b + rho G^T (d - u)
```

where:

```text
A = global z-sharded forward projection
B = TIGRE matched Atb backprojection
G = sharded TV gradient
rho = ADMM penalty
```

The RHS is formed as:

```text
rhs_data = B W^2 b
rhs      = rhs_data + rho * G^T(d - u)
```

The matrix-vector product used by GMRES is:

```text
M(v) = B W^2 A v + rho G^T G v
```

This is implemented inside `ZShardedTigreADMMGMRESReconstructor.reconstruct()`:

```python
def matvec(v):
    data = operator.normal(v, projection_weights)
    tv = gradient_adjoint_sharded(*gradient_sharded(v))
    data.axpy(rho, tv)
    return data
```

### Positivity Projection

After GMRES returns the new x:

```text
x = max(x, 0)
```

if positivity is enabled.

### d-Update

Compute:

```text
g = Gx
z = g + u
d = shrink(z, lambda / rho)
```

### Dual Update

The scaled dual update is:

```text
u = u + Gx - d
```

## GMRES Details

The solver uses restarted GMRES on `ShardedVolume`.

For the linear system:

```text
M x = rhs
```

starting from `x0`, GMRES computes:

```text
r0   = rhs - M x0
beta = ||r0||
q0   = r0 / beta
```

Then Arnoldi iteration builds an orthonormal Krylov basis:

```text
K_j = span(q0, M q0, M^2 q0, ..., M^j q0)
```

For each step `j`:

```text
v = M q_j
h_i,j = <q_i, v>
v = v - h_i,j q_i
```

Optional reorthogonalization repeats the projection step for numerical stability.

The small least-squares problem is:

```text
min_y || beta e1 - H_j y ||_2
```

Then:

```text
x_new = x_old + sum_i y_i q_i
```

The restart parameter controls how many full-volume basis vectors can be kept before restarting.

Memory note:

```text
GMRES basis storage scales with restart + 1 full sharded volumes.
```

This is why `gmres_restart` strongly affects memory.

## End-to-End V3 Run Workflow

The pipeline flow is:

1. Load config.
2. Validate metadata and projection files.
3. Preprocess projections:

```text
I, flat, dark -> transmission -> -log(transmission)
```

4. Build TIGRE geometry.
5. Select solver:

```yaml
mbir:
  solver: tigre_zsharded_admm_gmres
```

6. Select GPUs.
7. Build V3 memory plan.
8. Partition the volume along z:

```python
partition_volume_z(params.volume_voxels, shard_count, gpu_ids=selected_gpu_ids)
```

9. Write `zshard_plan.json`.
10. Construct `ZShardedTigreOperator`.
11. Run native adjointness diagnostic if possible.
12. Construct `ZShardedTigreADMMGMRESReconstructor`.
13. Precompute:

```text
rhs_data = B W^2 b
```

14. Initialize `x` from FDK, zeros, existing FDK, or configured mode.
15. Run ADMM iterations.
16. Save final volume and metrics.
17. Write diagnostics and reports.

## The `device_tigre` Operator Workflow

This is the most important pathway.

### Forward Projection Batch

Input:

```text
x_sharded = (x_0, x_1, ..., x_{S-1}) as host NumPy arrays
angle batch I
```

Algorithm:

```text
out_gpu = zeros((len(I), rows, cols)) on GPU

for each shard s:
    x_s_gpu = cupy.asarray(x_s)
    y_s_gpu = native_tigre_Ax(x_s_gpu, geo_s, angles_I)
    out_gpu += y_s_gpu
    free temporary x_s_gpu and y_s_gpu blocks

y_I = out_gpu.get()
free out_gpu blocks
return y_I as host NumPy array
```

Mathematically:

```text
y_I = sum_s A_{s,I} x_s
```

### Backprojection Batch

Input:

```text
r_I = global projection batch or residual as host NumPy array
angle batch I
```

Algorithm:

```text
for each shard s:
    r_gpu = cupy.asarray(r_I)
    update_s_gpu = native_tigre_Atb(r_gpu, geo_s, angles_I)
    update_s = update_s_gpu.get()
    out_s += update_s
    free temporary r_gpu and update_s_gpu blocks
```

Mathematically:

```text
out_s += B_{s,I} r_I
```

The global backprojection over all batches is:

```text
B r = [sum_I B_{0,I} r_I,
       sum_I B_{1,I} r_I,
       ...,
       sum_I B_{S-1,I} r_I]
```

## Why This Is Not Slab Reconstruction

Independent slab reconstruction would do:

```text
for each shard s:
    solve x_s using only A_s and b
```

That would ignore the fact that every projection ray sees the whole object.

V3 does not do that.

V3 does:

```text
for each projection batch I:
    y_I = sum_s A_{s,I} x_s
    residual_I = y_I - b_I
    for each shard s:
        gradient_s += B_{s,I} residual_I
```

The residual is global, because it is computed after summing all shard contributions.

That is the key global coupling.

## Memory Model

Memory estimation lives in `zsharded_memory.py`.

Let:

```text
Nz, Ny, Nx = volume dimensions
rows, cols = detector dimensions
P          = projection count
K          = projection batch size
S          = shard count
G          = GPU count
R          = gmres_restart
bytes_v    = bytes per volume voxel, usually 4 for float32
bytes_p    = bytes per projection pixel, usually 4 for float32
```

### Single Full Volume Size

```text
one_volume_gib = Nz * Ny * Nx * bytes_v / 1024^3
```

### One Shard Size

```text
shard_volume_gib = one_volume_gib / S
```

### Projection Batch Size

```text
projection_batch_gib = K * rows * cols * bytes_p / 1024^3
```

### Full Projection Stack Size

```text
full_projection_stack_gib = P * rows * cols * bytes_p / 1024^3
```

### ADMM-GMRES State Factor

By default:

```text
volume_state_factor = 6 + (R + 1) + 8 * (tv_bytes / volume_bytes)
```

For float32 TV and float32 volume arrays:

```text
volume_state_factor = 6 + (R + 1) + 8
                    = R + 15
```

For `gmres_restart = 12`:

```text
volume_state_factor = 27
```

The rough interpretation is:

```text
x, x_previous, rhs, matvec result, residual,
GMRES basis vectors,
d/u gradient fields,
TV scratch
```

### Streamed `device_tigre` Host State

In normal streamed `device_tigre`:

```text
host_solver_state_gib = one_volume_gib * volume_state_factor
```

GPU active shard state is estimated as:

```text
per_gpu_active_shard_state_gib = shard_volume_gib
```

TIGRE scratch is estimated as:

```text
estimated_tigre_scratch_gib = 1.35 * shard_volume_gib
                             + 2 * projection_batch_gib
```

So VRAM is controlled mostly by:

```text
shard size
projection batch size
TIGRE internal scratch
```

Host RAM is controlled mostly by:

```text
full volume size
GMRES restart
TV/ADMM state
```

### `device_tigre_resident` GPU State

In full resident mode:

```text
shards_per_gpu = ceil(S / G)
per_gpu_resident_solver_state_gib =
    shard_volume_gib * shards_per_gpu * volume_state_factor
```

This is much larger because all solver vectors stay on GPU.

## Example: 1010 x 1010 x 1010, 201 Views

For:

```text
Volume:              1010 x 1010 x 1010
Detector:            1010 x 1010
Projection views:    201
Projection batch:    100
Shard count:         8
GPU count:           1
Residency mode:      device_tigre
GMRES restart:       12
```

The current planner reports approximately:

```text
Estimated host solver volume-like state: 103.63 GiB
Estimated per-GPU active shard state:     0.48 GiB
Projection batch:                         0.38 GiB
Full projection stack:                    0.76 GiB
Estimated TIGRE scratch:                  1.41 GiB
```

Interpretation:

- This is not a 103 GiB VRAM requirement in streamed `device_tigre`.
- The A5000 active shard path is modest because only one shard is streamed through GPU.
- The main pressure is host RAM from ADMM-GMRES state.
- Reducing `projection_batch_size` reduces projection batch memory and some scratch.
- Reducing `gmres_restart` reduces host solver state.
- Increasing shard count reduces active GPU shard size but does not reduce full host GMRES state.

## Recommended Config For Strict Streamed `device_tigre`

Use:

```yaml
mbir:
  solver: tigre_zsharded_admm_gmres

zsharded_admm:
  shard_count: 8
  residency_mode: device_tigre
  require_strict_gpu_residency: true
  projection_batch_size: 100
  gmres_restart: 12
  gmres_max_iterations: 30
```

For tighter RAM or early testing:

```yaml
zsharded_admm:
  projection_batch_size: 25
  gmres_restart: 4
  gmres_max_iterations: 8
```

Those settings reduce runtime memory pressure, but may change convergence speed.

## Diagnostics Written By V3

V3 writes additional diagnostics into each run folder:

```text
zshard_plan.json
v3_memory_plan.json
v3_operator_report.txt
```

### `zshard_plan.json`

Contains:

```text
solver
residency_mode_requested
require_strict_gpu_residency
shards
```

Each shard includes:

```text
index
z_start
z_stop
z_slices
global_volume_shape
gpu_id
```

### `v3_memory_plan.json`

Contains host and GPU memory estimates:

```text
host_volume_state_gb
per_gpu_volume_state_gb
projection_batch_gb
full_projection_stack_gb
staged_host_buffer_gb
estimated_tigre_scratch_gb
warnings
```

### `v3_operator_report.txt`

Contains:

```text
residency mode
projection shape
global volume shape
projection batch size
shard count
selected TIGRE GPUs
per-shard z ranges and z origins
native adjointness diagnostic
```

The native adjointness diagnostic computes:

```text
lhs = <A x, y>
rhs = <x, B y>
relative_error = |lhs - rhs| / max(|lhs|, |rhs|, 1)
```

This is diagnostic only. V3 uses GMRES because `A` and `B` may not be a perfectly matched transpose pair.

## Metrics During Reconstruction

Each ADMM iteration records:

```text
objective
data_fidelity
tv_term
primal_residual
dual_residual
relative_x_change
gmres_relative_residual
gmres_iterations
projection_batches
shard_count
gpu_count
residency_mode
```

The objective is:

```text
objective = data_fidelity + tv_term
```

where:

```text
data_fidelity = 0.5 * ||A x - b||_2^2
tv_term       = lambda * TV_epsilon(x)
```

The primal residual is:

```text
||Gx - d||
```

The dual residual is:

```text
rho * ||G^T(d - d_previous)||
```

The relative x change is:

```text
||x - x_previous|| / max(||x_previous||, 1e-12)
```

## Important Guarantees

The `device_tigre` pathway guarantees:

- It uses the native CuPy device-pointer bridge if selected and available.
- It fails closed when strict residency is required and the bridge is missing.
- It preserves TIGRE `Ax` and matched TIGRE `Atb` physics.
- It preserves global z-shard coupling through summed projections.
- It streams one active z-shard through GPU in normal `device_tigre`.
- It does not silently switch to independent slab reconstruction.

## Important Non-Guarantees

The `device_tigre` pathway does not guarantee:

- That ADMM-GMRES host memory will fit in workstation RAM.
- That TIGRE `Ax` and matched `Atb` are exactly adjoint.
- That high `gmres_restart` is feasible for 1000-cubed data on a low-RAM host.
- That `device_tigre_resident` will fit on a 24 GB A5000 for full 1000-cubed volumes.

## Practical Tuning

If GPU VRAM is low:

- Increase `shard_count`.
- Lower `projection_window_views` or `projection_batch_size`.
- Use `device_tigre_hybrid` or `device_tigre_streamed`, not forced `device_tigre_resident`.

If host RAM is low:

- Lower `gmres_restart`.
- Lower `gmres_max_iterations` for testing.
- Use a host with more RAM.
- Use a lower-memory solver path if ADMM-GMRES state is too large.

If convergence is poor:

- Increase `gmres_restart`.
- Increase `gmres_max_iterations`.
- Check geometry, center offset, angle sign, and preprocessing.
- Tune `rho`.
- Tune `lambda_tv`.

## Minimal Smoke Tests

Basic app self-test:

```powershell
python mbir.py --self-test
```

Focused V3 tests:

```powershell
python -m pytest tv_mbir_ct_recon/tests/test_v3_zsharded_math.py -q
```

Native bridge preflight:

```powershell
python tools/build_tigre_device_backend.py --preflight-only --tigre-source tools/TIGRE
```

Build/install native bridge:

```powershell
python tools/build_tigre_device_backend.py --tigre-source tools/TIGRE
```

## Conceptual Summary

V3 `device_tigre` is best understood as:

```text
Host-resident ADMM-GMRES over a globally coupled sharded volume,
with each TIGRE physics operation executed by streaming one z-shard
through a native CuPy device-pointer bridge to TIGRE CUDA kernels.
```

The most important formula is:

```text
A_I x = sum_s A_{s,I} x_s
```

and the most important implementation detail is:

```text
device_tigre:          one active shard on GPU at a time
device_tigre_resident: all solver shards on GPU
```

That difference is what makes the normal `device_tigre` pathway suitable for A5000-style VRAM limits while preserving full-volume, globally coupled TIGRE reconstruction physics.
