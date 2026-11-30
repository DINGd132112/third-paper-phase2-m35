# coding: utf-8
"""CLI: M3.5 unified MDN-Diffusion fusion experiments.

Examples:
    python scripts/run_m35.py --stage main            # 9 main methods x 3 DGP x 10 seeds
    python scripts/run_m35.py --stage ablations       # all ablations/controls
    python scripts/run_m35.py --stage all             # full matrix
    python scripts/run_m35.py --smoke                 # tiny code-path smoke (NOT formal results)
    python scripts/run_m35.py --method E F --dgp mixture --seeds 0 1
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sadiff.config import load_config, parse_cli_overrides  # noqa: E402
from sadiff.experiments import m35_runner  # noqa: E402
from sadiff.experiments.m35_configs import apply_smoke_overrides, load_m35_config  # noqa: E402
from sadiff.log_utils import get_logger  # noqa: E402
from sadiff.reproducibility import seed_everything  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="M3.5 unified MDN-Diffusion experiments")
    parser.add_argument("--config", default=str(ROOT / "configs" / "m35.yaml"))
    parser.add_argument("--method", nargs="*", default=None, help="method ids (default: stage list)")
    parser.add_argument("--dgp", nargs="*", default=None, help="DGP families (default: config)")
    parser.add_argument("--seeds", nargs="*", type=int, default=None)
    parser.add_argument("--stage", default="all", choices=["main", "ablations", "all"])
    parser.add_argument("--smoke", action="store_true", help="tiny smoke run (not formal results)")
    parser.add_argument("--force", action="store_true", help="re-run even if completed")
    parser.add_argument("--resume", action="store_true",
                        help="resume completed runs (default behaviour; explicit flag kept for symmetry)")
    parser.add_argument("--no-resume", action="store_true", help="disable resume")
    parser.add_argument("--device", default=None)
    parser.add_argument("--set", dest="overrides", action="append", default=None,
                        help="config override key.sub=value (YAML)")
    args = parser.parse_args(argv)

    os.chdir(ROOT)
    cfg = load_config(Path(args.config), parse_cli_overrides(args.overrides))
    if args.smoke:
        cfg = apply_smoke_overrides(cfg)
    seed_everything(0)
    log_name = "m35_smoke.log" if args.smoke else "m35.log"
    logger = get_logger(Path(cfg["run"]["reports_dir"]) / "logs" / log_name)
    logger.info("config=%s stage=%s smoke=%s methods=%s", args.config, args.stage, args.smoke, args.method)

    summary = m35_runner.run(
        cfg, methods=args.method, dgps=args.dgp, seeds=args.seeds, stage=args.stage,
        smoke=args.smoke, force=args.force, resume=not args.no_resume,
        device_name=args.device, logger=logger,
    )
    print("\n=== M3.5 run summary ===")
    print(f"completed={summary['completed']} failed={summary['failed']} skipped={summary['skipped']}")
    if summary["failed"]:
        print("failed runs:")
        for item in summary["failed_runs"]:
            print("  ", item)
        print("\nNOTE: failures are recorded under artifacts/m35_runs/<method>/<dgp>/s<seed>/error.log")
        print("Re-run the same command to resume; analysis must treat failed runs as missing.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
