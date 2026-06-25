from __future__ import annotations

import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    project_dir = Path(__file__).resolve().parent / "tv_mbir_ct_recon"
    sys.path.insert(0, str(project_dir))
    from app import main as app_main

    args = list(argv if argv is not None else sys.argv[1:])
    if not any(arg == "--cluster-mode" for arg in args):
        args.append("--cluster-mode")
    if not any(arg == "--solver" or arg.startswith("--solver=") for arg in args):
        args.extend(["--solver", "tigre_zsharded_admm_gmres"])
    return int(app_main(args))


if __name__ == "__main__":
    raise SystemExit(main())
