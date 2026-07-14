from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

from src.admm_tv_mbir import ADMMTVMBIRReconstructor
from src.cg_solver import conjugate_gradient
from src.config import AppConfig, load_config
from src.fast_pipeline import execute_fast_pipeline
from src.pipeline import execute_pipeline
from src.tigre_ops import tigre_available
from src.tv_ops import adjointness_error, gradient_3d, gradient_adjoint_3d


class IdentityOperator:
    def __init__(self, shape: tuple[int, int, int]) -> None:
        self.volume_shape = shape
        self.projection_shape = shape

    def forward(self, x):
        return np.asarray(x, dtype=np.float32)

    def backproject(self, y):
        return np.asarray(y, dtype=np.float32)

    def normal(self, x):
        return np.asarray(x, dtype=np.float32)


def run_self_test() -> int:
    err = adjointness_error((5, 6, 7), seed=11)
    if err > 1e-5:
        raise AssertionError(f"TV adjointness error too large: {err}")
    diag = np.array([2.0, 4.0, 8.0], dtype=np.float32)
    rhs = np.array([2.0, 8.0, 24.0], dtype=np.float32)
    result = conjugate_gradient(lambda x: diag * x, rhs, max_iterations=10, tolerance=1e-7)
    if not np.allclose(result.x, np.array([1.0, 2.0, 3.0], dtype=np.float32), atol=1e-5):
        raise AssertionError(f"CG self-test failed: {result.x}")
    cfg = AppConfig()
    cfg.mbir.max_admm_iterations = 2
    cfg.mbir.inner_cg_iterations = 5
    cfg.mbir.lambda_tv = 0.01
    cfg.mbir.rho = 0.1
    phantom = np.zeros((5, 6, 7), dtype=np.float32)
    phantom[2, 2:4, 2:5] = 1.0
    solver = ADMMTVMBIRReconstructor(IdentityOperator(phantom.shape), cfg.mbir)
    recon = solver.reconstruct(phantom, x0=np.zeros_like(phantom))
    if recon.volume.shape != phantom.shape:
        raise AssertionError("ADMM self-test returned wrong shape.")
    available, message = tigre_available()
    print("Self-test passed.")
    print(f"TV adjointness relative error: {err:.3g}")
    print(f"TIGRE available: {available} ({message})")
    return 0


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="TomoAnchor CT reconstruction for Zeiss Versa data")
    parser.add_argument("--config", type=str, help="YAML configuration file")
    parser.add_argument("--gui", action="store_true", help="Launch the GUI")
    parser.add_argument("--preprocess-only", action="store_true", help="Run only metadata validation and preprocessing")
    parser.add_argument("--run-fdk", action="store_true", help="Run FDK reconstruction")
    parser.add_argument("--run-mbir", action="store_true", help="Run TV-MBIR reconstruction")
    parser.add_argument("--run-fast", action="store_true", help="Run the complete fast anchor-guided reconstruction workflow")
    parser.add_argument("--run-fdk-sweep", action="store_true", help="Run fast preprocessing, anchor splitting, and FDK filter sweep")
    parser.add_argument("--make-prior", action="store_true", help="Create the training-free prior from an existing fast FDK result")
    parser.add_argument("--run-mbir-lite", action="store_true", help="Run prior-anchored MBIR-lite from existing fast outputs")
    parser.add_argument("--run-fast-qc", action="store_true", help="Create the fast reconstruction QC report from existing outputs")
    parser.add_argument("--fast-run-folder", type=str, help="Existing run folder to resume for stage-only fast commands")
    parser.add_argument("--solver", type=str, help="Override MBIR solver, e.g. pdhg_gpu_resident or tigre_zsharded_admm_gmres")
    parser.add_argument("--gpus", type=str, help="Override GPU selection, e.g. auto, single, or 0,1")
    parser.add_argument("--batch-views", type=str, help="Override GPU-resident projection batch views or 'auto'")
    parser.add_argument("--tv-dual-dtype", type=str, choices=["float16", "float32"], help="Override GPU-resident TV dual dtype")
    parser.add_argument("--checkpoint-every", type=int, help="GPU-resident/V3 checkpoint interval")
    parser.add_argument("--preview-every", type=int, help="GPU-resident/V3 preview interval")
    parser.add_argument("--metrics-every", type=int, help="GPU-resident/V3 metrics interval")
    parser.add_argument("--cluster-mode", action="store_true", help="Run CLI MBIR in headless cluster mode")
    parser.add_argument("--z-shards", type=str, help="V3 z-shard count: auto or an integer")
    parser.add_argument(
        "--v3-residency",
        type=str,
        choices=["auto", "staged_tigre", "device_tigre", "device_tigre_hybrid", "device_tigre_streamed", "device_tigre_resident"],
        help="V3 residency mode",
    )
    parser.add_argument("--require-strict-gpu-residency", action="store_true", help="Fail unless V3 device_tigre is available")
    parser.add_argument("--v3-vram-safety-fraction", type=float, help="V3 usable VRAM safety fraction")
    parser.add_argument("--v3-min-free-vram-gb", type=float, help="V3 minimum free VRAM to leave unused per GPU")
    parser.add_argument("--v3-reserve-vram-gb", type=float, help="V3 fixed VRAM reserve per GPU")
    parser.add_argument(
        "--v3-projection-residency",
        type=str,
        choices=["auto", "full_stack_gpu", "windowed_gpu", "host_pinned"],
        help="V3 projection stack/window residency policy",
    )
    parser.add_argument(
        "--v3-vector-cache-policy",
        type=str,
        choices=["auto", "off", "full_current_vector", "shard_group", "lru"],
        help="V3 hybrid input-vector cache policy",
    )
    parser.add_argument("--v3-shard-group-slices", type=str, help="V3 hybrid shard-group slices or 'auto'")
    parser.add_argument("--v3-projection-window-views", type=str, help="V3 hybrid projection window views or 'auto'")
    parser.add_argument("--v3-require-full-solver-residency", action="store_true", help="Fail unless full V3 solver state fits on GPU")
    parser.add_argument("--gmres-restart", type=int, help="V3 GMRES restart length")
    parser.add_argument("--gmres-max-iterations", type=int, help="V3 GMRES maximum inner iterations")
    parser.add_argument("--gmres-tolerance", type=float, help="V3 GMRES relative tolerance")
    parser.add_argument("--projection-batch-size", type=int, help="Projection batch size for legacy streaming or V3")
    parser.add_argument("--runtime-scratch-dir", type=str, help="V3 local scratch directory for cluster runs")
    parser.add_argument("--self-test", action="store_true", help="Run lightweight non-GUI checks")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv or sys.argv[1:])
    if args.self_test:
        return run_self_test()
    fast_requested = bool(args.run_fast or args.run_fdk_sweep or args.make_prior or args.run_mbir_lite or args.run_fast_qc)
    if args.gui or not (args.config or args.preprocess_only or args.run_fdk or args.run_mbir or args.cluster_mode or fast_requested):
        _prepare_visible_gui_environment()
        try:
            from src.gui.main_window import run_app
        except ImportError as exc:
            print(f"Could not import GUI dependencies: {exc}", file=sys.stderr)
            return 2
        return run_app(sys.argv)
    if not args.config:
        print("--config is required for command-line reconstruction.", file=sys.stderr)
        return 2
    config = load_config(args.config)
    _apply_cli_overrides(config, args)
    if fast_requested:
        result = execute_fast_pipeline(
            config,
            run_fdk_sweep=args.run_fdk_sweep,
            make_prior=args.make_prior,
            run_mbir_lite=args.run_mbir_lite,
            run_qc=args.run_fast_qc,
            run_all=args.run_fast,
            fast_run_folder=args.fast_run_folder,
        )
        print(f"Run folder: {result.run_folders.root}")
        if result.fdk_sweep_result is not None:
            print(f"Fast FDK filter: {result.fdk_sweep_result.best_filter}")
        if result.mbir_lite_result is not None:
            print(f"MBIR-lite status: {result.mbir_lite_result.message}")
        if result.qc_report_path is not None:
            print(f"QC report: {result.qc_report_path}")
        return 0
    result = execute_pipeline(
        config,
        run_fdk=args.run_fdk,
        run_mbir=bool(args.run_mbir or args.cluster_mode),
        preprocess_only=args.preprocess_only,
    )
    print(f"Run folder: {result.run_folders.root}")
    print(f"Attenuation/TIGRE input shape: {result.attenuation_shape}")
    if result.mbir_result is not None:
        print(f"MBIR status: {result.mbir_result.message}")
    return 0


def _apply_cli_overrides(config: AppConfig, args: argparse.Namespace) -> None:
    if args.solver:
        config.mbir.solver = str(args.solver)
        if str(args.solver).strip().lower() in {"pdhg_gpu_resident", "gpu_resident_pdhg", "resident_pdhg", "gpu_pdhg"}:
            config.gpu_pdhg.enabled = True
        if str(args.solver).strip().lower() in {
            "tigre_zsharded_admm_gmres",
            "zsharded_admm_gmres",
            "admm_gmres_zsharded",
            "tomoanchor_v3",
        }:
            config.zsharded_admm.enabled = True
    if args.gpus:
        config.gpu.gpu_selector = str(args.gpus)
        config.gpu_pdhg.gpus = str(args.gpus)
        config.zsharded_admm.gpus = str(args.gpus)
    if args.batch_views:
        text = str(args.batch_views).strip()
        config.gpu_pdhg.batch_views = "auto" if text.lower() == "auto" else int(text)
    if args.tv_dual_dtype:
        config.gpu_pdhg.tv_dual_dtype = str(args.tv_dual_dtype)
        config.mbir.pdhg_dual_dtype = str(args.tv_dual_dtype)
    if args.checkpoint_every is not None:
        config.gpu_pdhg.checkpoint_every = max(1, int(args.checkpoint_every))
        config.zsharded_admm.checkpoint_every = max(1, int(args.checkpoint_every))
    if args.preview_every is not None:
        config.gpu_pdhg.preview_every = max(1, int(args.preview_every))
        config.zsharded_admm.preview_every = max(1, int(args.preview_every))
    if args.metrics_every is not None:
        config.gpu_pdhg.metrics_every = max(1, int(args.metrics_every))
        config.zsharded_admm.metrics_every = max(1, int(args.metrics_every))
    if args.cluster_mode:
        config.gpu_pdhg.cluster_mode = True
    if args.z_shards:
        text = str(args.z_shards).strip()
        config.zsharded_admm.shard_count = "auto" if text.lower() == "auto" else int(text)
    if args.v3_residency:
        config.zsharded_admm.residency_mode = str(args.v3_residency)
    if args.require_strict_gpu_residency:
        config.zsharded_admm.require_strict_gpu_residency = True
    if args.v3_vram_safety_fraction is not None:
        config.zsharded_admm.vram_safety_fraction = min(1.0, max(0.01, float(args.v3_vram_safety_fraction)))
    if args.v3_min_free_vram_gb is not None:
        config.zsharded_admm.min_free_vram_gb = max(0.0, float(args.v3_min_free_vram_gb))
    if args.v3_reserve_vram_gb is not None:
        config.zsharded_admm.reserve_vram_gb = max(0.0, float(args.v3_reserve_vram_gb))
    if args.v3_projection_residency:
        config.zsharded_admm.projection_residency = str(args.v3_projection_residency)
    if args.v3_vector_cache_policy:
        config.zsharded_admm.vector_cache_policy = str(args.v3_vector_cache_policy)
    if args.v3_shard_group_slices:
        text = str(args.v3_shard_group_slices).strip()
        config.zsharded_admm.shard_group_slices = "auto" if text.lower() == "auto" else max(1, int(text))
    if args.v3_projection_window_views:
        text = str(args.v3_projection_window_views).strip()
        config.zsharded_admm.projection_window_views = "auto" if text.lower() == "auto" else max(1, int(text))
    if args.v3_require_full_solver_residency:
        config.zsharded_admm.require_full_solver_residency = True
    if args.gmres_restart is not None:
        config.zsharded_admm.gmres_restart = max(1, int(args.gmres_restart))
    if args.gmres_max_iterations is not None:
        config.zsharded_admm.gmres_max_iterations = max(1, int(args.gmres_max_iterations))
    if args.gmres_tolerance is not None:
        config.zsharded_admm.gmres_tolerance = max(0.0, float(args.gmres_tolerance))
    if args.projection_batch_size is not None:
        config.mbir.projection_batch_size = max(1, int(args.projection_batch_size))
        config.zsharded_admm.projection_batch_size = max(1, int(args.projection_batch_size))
    if args.runtime_scratch_dir:
        config.zsharded_admm.runtime_scratch_dir = str(args.runtime_scratch_dir)


def _prepare_visible_gui_environment() -> None:
    if os.environ.get("TOMOANCHOR_ALLOW_OFFSCREEN_GUI", "").strip().lower() in {"1", "true", "yes"}:
        return
    if os.environ.get("QT_QPA_PLATFORM", "").strip().lower() == "offscreen":
        os.environ.pop("QT_QPA_PLATFORM", None)


if __name__ == "__main__":
    raise SystemExit(main())
