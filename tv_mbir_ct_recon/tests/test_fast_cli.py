from __future__ import annotations

from app import _apply_cli_overrides, parse_args
from src.config import AppConfig


def test_fast_cli_flags_parse() -> None:
    args = parse_args(
        [
            "--config",
            "cfg.yaml",
            "--run-fdk-sweep",
            "--make-prior",
            "--run-mbir-lite",
            "--run-fast-qc",
            "--fast-run-folder",
            "output/run_1",
        ]
    )

    assert args.config == "cfg.yaml"
    assert args.run_fdk_sweep is True
    assert args.make_prior is True
    assert args.run_mbir_lite is True
    assert args.run_fast_qc is True
    assert args.fast_run_folder == "output/run_1"


def test_v3_cli_interval_overrides_apply_to_zsharded_config() -> None:
    args = parse_args(
        [
            "--config",
            "cfg.yaml",
            "--solver",
            "tigre_zsharded_admm_gmres",
            "--checkpoint-every",
            "7",
            "--preview-every",
            "3",
            "--metrics-every",
            "2",
        ]
    )
    cfg = AppConfig()

    _apply_cli_overrides(cfg, args)

    assert cfg.zsharded_admm.enabled is True
    assert cfg.zsharded_admm.checkpoint_every == 7
    assert cfg.zsharded_admm.preview_every == 3
    assert cfg.zsharded_admm.metrics_every == 2
    assert cfg.gpu_pdhg.checkpoint_every == 7
    assert cfg.gpu_pdhg.preview_every == 3
    assert cfg.gpu_pdhg.metrics_every == 2
