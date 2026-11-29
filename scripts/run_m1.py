# coding: utf-8
"""CLI: M1 MDN teacher — conditional density, noised score, score Jacobian vs oracle.

Example:
    python scripts/run_m1.py --config configs/m1_teacher.yaml --families gaussian --seeds 0 1 2
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sadiff.cli.common import build_parser, prepare  # noqa: E402
from sadiff.experiments import m1  # noqa: E402


def main(argv=None) -> int:
    parser = build_parser("M1 MDN teacher vs oracle", "m1_teacher.yaml")
    args = parser.parse_args(argv)
    cfg, logger = prepare(args)
    result = m1.run(cfg, families=args.families, seeds=args.seeds, device_name=args.device, logger=logger)
    summary = result["summary"]
    print("\n=== M1 summary (Val split, mean over seeds) ===")
    header = f"{'scope':12s} {'nll':>8s} {'gap':>8s} {'crossP':>8s} {'NRMSE':>8s} {'energy':>8s} {'AUROC':>7s}"
    print(header)
    for family in sorted(summary["families"]):
        s = summary["families"][family]
        print(f"{family:12s} {s['nll_teacher']['mean']:8.4f} {s['nll_gap']['mean']:8.4f} "
              f"{s['cross_pearson']['mean']:8.4f} {s['cross_nrmse']['mean']:8.4f} "
              f"{s['cross_energy']['mean']:8.4f} {s['detection_auroc']['mean']:7.4f}")
    s = summary["overall"]
    print(f"{'overall':12s} {s['nll_teacher']['mean']:8.4f} {s['nll_gap']['mean']:8.4f} "
          f"{s['cross_pearson']['mean']:8.4f} {s['cross_nrmse']['mean']:8.4f} "
          f"{s['cross_energy']['mean']:8.4f} {s['detection_auroc']['mean']:7.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
