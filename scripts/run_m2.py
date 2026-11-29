# coding: utf-8
"""CLI: M2 standard VP conditional diffusion (epsilon prediction / DSM / score conversion).

Example:
    python scripts/run_m2.py --config configs/m2_diffusion.yaml --families gaussian --seeds 0 1 2
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sadiff.cli.common import build_parser, prepare  # noqa: E402
from sadiff.experiments import m2  # noqa: E402


def main(argv=None) -> int:
    parser = build_parser("M2 standard VP conditional diffusion", "m2_diffusion.yaml")
    args = parser.parse_args(argv)
    cfg, logger = prepare(args)
    result = m2.run(cfg, families=args.families, seeds=args.seeds, device_name=args.device, logger=logger)
    summary = result["summary"]
    print("\n=== M2 summary (Val split, mean over seeds) ===")
    print(f"{'scope':12s} {'valDSM':>8s} {'scoreRMSE':>10s} {'crossP':>8s} {'NRMSE':>8s} {'AUROC':>8s}")
    for family in sorted(summary["families"]):
        s = summary["families"][family]
        print(f"{family:12s} {s['val_dsm']['mean']:8.4f} {s['score_rmse']['mean']:10.4f} "
              f"{s['cross_pearson']['mean']:8.4f} {s['cross_nrmse']['mean']:8.4f} "
              f"{s['detection_auroc']['mean']:8.4f}")
    s = summary["overall"]
    print(f"{'overall':12s} {s['val_dsm']['mean']:8.4f} {s['score_rmse']['mean']:10.4f} "
          f"{s['cross_pearson']['mean']:8.4f} {s['cross_nrmse']['mean']:8.4f} "
          f"{s['detection_auroc']['mean']:8.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
