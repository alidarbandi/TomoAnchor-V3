from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np


def _repo_paths() -> None:
    root = Path(__file__).resolve().parents[1]
    package_root = root / "tv_mbir_ct_recon"
    sys.path.insert(0, str(package_root))


def main(argv: list[str] | None = None) -> int:
    _repo_paths()
    from src.geometry_tigre import GeometryParams
    from src.gpu_projector_leap import (
        LeapProjectorUnavailable,
        LeapTorchConeBeamProjectorBackend,
        check_leap_torch_support,
        run_leap_adjointness,
    )
    from src.gpu_runtime import require_cupy

    parser = argparse.ArgumentParser(description="Debug LEAP Torch cone-beam projector adjointness.")
    parser.add_argument("--size", type=int, default=16, help="Cubic volume side length.")
    parser.add_argument("--rows", type=int, default=None, help="Detector rows. Defaults to --size.")
    parser.add_argument("--cols", type=int, default=None, help="Detector columns. Defaults to --size.")
    parser.add_argument("--angles", type=int, default=5, help="Number of projection angles.")
    parser.add_argument("--trials", type=int, default=3, help="Random adjointness trials.")
    parser.add_argument("--gpu", type=int, default=0, help="CUDA GPU index.")
    parser.add_argument("--geometry-mode", choices=["modular", "cone"], default="modular")
    args = parser.parse_args(argv)

    try:
        for line in check_leap_torch_support(args.gpu):
            print(line)
    except LeapProjectorUnavailable as exc:
        print(str(exc))
        return 2

    rows = int(args.rows if args.rows is not None else args.size)
    cols = int(args.cols if args.cols is not None else args.size)
    params = GeometryParams(
        source_detector_distance_mm=120.0,
        source_origin_distance_mm=80.0,
        detector_pixel_size_mm=(1.0, 1.0),
        detector_pixels=(rows, cols),
        voxel_size_mm=(1.0, 1.0, 1.0),
        volume_voxels=(int(args.size), int(args.size), int(args.size)),
        detector_offset_pixels=(0.0, 0.0),
        origin_offset_mm=(0.0, 0.0, 0.0),
        center_offset_pixels=0.0,
        center_shift_sign=1.0,
        use_center_correction=False,
        center_offset_method="detector_offset",
    )
    angles = np.linspace(0.0, np.pi, int(args.angles), endpoint=False, dtype=np.float32)
    cp = require_cupy()
    backend = LeapTorchConeBeamProjectorBackend(
        params,
        angles,
        cp=cp,
        gpu_index=int(args.gpu),
        geometry_mode=args.geometry_mode,
        logger=print,
    )
    try:
        report = run_leap_adjointness(backend, trials=int(args.trials))
    finally:
        backend.close()
    print()
    print("\n".join(report.summary_lines()))
    return 0 if report.passes(1.0e-2) else 1


if __name__ == "__main__":
    raise SystemExit(main())
