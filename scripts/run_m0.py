# coding: utf-8
"""CLI: M0 foundation verification (oracle density / score / Jacobian, splits, DGP).

Example:
    python scripts/run_m0.py --config configs/m0_foundation.yaml
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sadiff.cli.common import build_parser, prepare  # noqa: E402
from sadiff.experiments import m0  # noqa: E402


def main(argv=None) -> int:
    parser = build_parser("M0 foundation verification", "m0_foundation.yaml")
    args = parser.parse_args(argv)
    cfg, logger = prepare(args)
    report = m0.run(cfg, families=args.families, seed=0, device_name=args.device or "cpu", logger=logger)
    print("\n=== M0 summary (Val split) ===")
    for family, summary in report["summary"].items():
        print(
            f"{family:10s} AUROC={summary['auroc']:.4f} AUPRC={summary['auprc']:.4f} "
            f"min_true_edge_D={summary['min_true_edge_D']:.3e} "
            f"max_nontrue_edge_D={summary['max_nontrue_edge_D']:.3e} "
            f"checks_pass={summary['all_checks_pass']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
