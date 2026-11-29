# coding: utf-8
"""CLI: M3 Jacobian-aware diffusion — lambda pilot, arms A-D, final Test evaluation.

Workflow (docs/PROTOCOL.md §4):
1. ``python scripts/run_m3.py --pilot-only``      # Validation-only lambda_J pilot
2. write the chosen lambda_J into configs/m3_jacobian.yaml and commit
3. ``python scripts/run_m3.py --skip-pilot``      # final arms + Test evaluation + Q1-Q3
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sadiff.cli.common import build_parser, prepare  # noqa: E402
from sadiff.experiments import m3  # noqa: E402
from sadiff.reproducibility import resolve_device, resolve_dtype  # noqa: E402


def _print_pilot(record) -> None:
    print("\n=== lambda_J pilot (Val only) ===")
    print(f"{'lambda_J':>10s} {'crossP':>8s} {'NRMSE':>8s} {'energy':>8s} {'valDSM':>8s}")
    for row in record["rows"]:
        print(f"{row['lambda_j']:10.4g} {row['cross_pearson']:8.4f} {row['cross_nrmse']:8.4f} "
              f"{row['cross_energy']:8.4f} {row['val_dsm']:8.4f}")
    print(f"chosen lambda_J = {record['chosen_lambda']:g} "
          f"(valid candidates: {record['valid_candidates']})")


def _print_verdicts(summary) -> None:
    print("\n=== M3 verdicts (pre-registered, Test) ===")
    for arm_key in ("A", "B", "C", "D"):
        arm = summary["arms"][arm_key]
        overall = arm["overall"]
        print(f"arm {arm_key}: crossP={overall['cross_pearson']['mean']:.4f}±{overall['cross_pearson']['std']:.4f} "
              f"NRMSE={overall['cross_nrmse']['mean']:.4f} energy={overall['cross_energy']['mean']:.3f} "
              f"AUROC={overall['detection_auroc']['mean']:.3f}")
    teacher = summary["teacher"]["overall"]
    print(f"teacher: crossP={teacher['cross_pearson']['mean']:.4f}")
    for question, family_verdicts in summary["verdicts"].items():
        print(f"{question}: overall={family_verdicts.get('overall')} " +
              " ".join(f"{family}={verdict}" for family, verdict in family_verdicts.items()
                       if family != "overall"))


def main(argv=None) -> int:
    parser = build_parser("M3 Jacobian-aware diffusion", "m3_jacobian.yaml")
    parser.add_argument("--pilot-only", action="store_true", help="run the Val-only lambda_J pilot")
    parser.add_argument("--skip-pilot", action="store_true",
                        help="reuse the lambda_J stored in configs/m3_jacobian.yaml")
    args = parser.parse_args(argv)
    cfg, logger = prepare(args)
    device = resolve_device(cfg["run"]["device"])
    dtype = resolve_dtype(cfg["run"]["dtype"])

    if args.pilot_only:
        record = m3.run_lambda_pilot(cfg, device, dtype, logger=logger)
        _print_pilot(record)
        return 0

    if args.skip_pilot:
        lambda_j = float(cfg["diffusion"]["jacobian"]["lambda_j"])
        if lambda_j <= 0.0:
            raise SystemExit("config lambda_j is not frozen yet; run --pilot-only first")
        result = m3.run_arms(cfg, lambda_j, list(args.families or cfg["data"]["families"]),
                             list(args.seeds or cfg["run"]["seeds"]), device, dtype, logger=logger)
    else:
        result = m3.run(cfg, families=args.families, seeds=args.seeds,
                        device_name=args.device, logger=logger)
        _print_pilot(result["pilot"]) if result.get("pilot") else None
    _print_verdicts(result["summary"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
