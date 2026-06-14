from __future__ import annotations

import argparse

import numpy as np


def _relative_error(lhs: float, rhs: float) -> float:
    return abs(lhs - rhs) / max(abs(lhs), abs(rhs), 1.0)


def _run_mode(args: argparse.Namespace, projector_mode: str) -> float:
    import torch
    from leaptorch import Projector

    device = torch.device(f"cuda:{int(args.gpu)}")
    phis = np.linspace(0.0, 360.0, int(args.views), endpoint=False).astype(np.float32)
    projector = Projector(
        forward_project=True,
        use_static=False,
        use_gpu=True,
        gpu_device=device,
        batch_size=int(args.batch),
    )
    projector.set_conebeam(
        int(args.views),
        int(args.rows),
        int(args.cols),
        float(args.detector_pixel_size),
        float(args.detector_pixel_size),
        (int(args.rows) - 1) / 2.0,
        (int(args.cols) - 1) / 2.0,
        phis,
        float(args.dso),
        float(args.dsd),
        0.0,
    )
    projector.set_volume(
        int(args.nx),
        int(args.ny),
        int(args.nz),
        float(args.voxel_size),
        float(args.voxel_size),
        0.0,
        0.0,
        0.0,
    )
    ok = projector.leapct.set_projector(projector_mode)
    print(
        f"mode={projector_mode} set_projector={ok} actual={projector.leapct.get_projector()} "
        f"param_id={projector.param_id}"
    )
    print(f"projection tensor shape: {tuple(projector.proj_data.shape)}")
    print(f"volume tensor shape: {tuple(projector.vol_data.shape)}")

    max_rel = 0.0
    for trial in range(int(args.trials)):
        torch.manual_seed(int(args.seed) + trial)
        x = torch.randn(
            (int(args.batch), int(args.nz), int(args.ny), int(args.nx)),
            device=device,
            dtype=torch.float32,
        ).contiguous()
        y = torch.randn(
            (int(args.batch), int(args.views), int(args.rows), int(args.cols)),
            device=device,
            dtype=torch.float32,
        ).contiguous()

        projector.forward_project = True
        projector.proj_data.fill_(0.0)
        ax = projector(x)
        torch.cuda.synchronize(device)

        projector.forward_project = False
        projector.vol_data.fill_(0.0)
        aty = projector(y)
        torch.cuda.synchronize(device)

        lhs = float(torch.sum(ax * y).item())
        rhs = float(torch.sum(x * aty).item())
        rel = _relative_error(lhs, rhs)
        max_rel = max(max_rel, rel)
        ratio = rhs / lhs if abs(lhs) > 1.0e-12 else float("nan")
        print(
            f"trial={trial} Ax.shape={tuple(ax.shape)} ATy.shape={tuple(aty.shape)} "
            f"lhs={lhs:.8g} rhs={rhs:.8g} rhs/lhs={ratio:.8g} rel={rel:.8g}"
        )

    print(f"max relative error for {projector_mode}: {max_rel:.8g}")

    if bool(args.check_overwrite):
        projector.forward_project = True
        projector.proj_data.fill_(123.0)
        _ = projector(torch.zeros((int(args.batch), int(args.nz), int(args.ny), int(args.nx)), device=device))
        torch.cuda.synchronize(device)
        forward_max = float(torch.max(torch.abs(projector.proj_data)).item())

        projector.forward_project = False
        projector.vol_data.fill_(123.0)
        _ = projector(torch.zeros((int(args.batch), int(args.views), int(args.rows), int(args.cols)), device=device))
        torch.cuda.synchronize(device)
        back_max = float(torch.max(torch.abs(projector.vol_data)).item())
        print(f"overwrite check {projector_mode}: zero-forward max={forward_max:.8g}, zero-back max={back_max:.8g}")

    return max_rel


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pure LEAP/PyTorch native adjointness diagnostic.")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--nz", type=int, default=32)
    parser.add_argument("--ny", type=int, default=32)
    parser.add_argument("--nx", type=int, default=32)
    parser.add_argument("--views", type=int, default=7)
    parser.add_argument("--rows", type=int, default=32)
    parser.add_argument("--cols", type=int, default=32)
    parser.add_argument("--voxel-size", type=float, default=1.0)
    parser.add_argument("--detector-pixel-size", type=float, default=1.0)
    parser.add_argument("--dso", type=float, default=500.0)
    parser.add_argument("--dsd", type=float, default=1000.0)
    parser.add_argument("--trials", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--modes", nargs="+", default=["SF", "VD"], choices=["SF", "VD"])
    parser.add_argument("--check-overwrite", action="store_true")
    args = parser.parse_args(argv)

    import torch

    if not torch.cuda.is_available():
        print("torch.cuda.is_available() is false; LEAP native GPU diagnostic cannot run.")
        return 2

    max_errors = [_run_mode(args, mode) for mode in args.modes]
    return 0 if max_errors and max(max_errors) < 1.0e-2 else 1


if __name__ == "__main__":
    raise SystemExit(main())
