# coding: utf-8
"""CLI: re-aggregate all recorded M3.5 runs (per-run table, mean±SD, paired stats, analysis)."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sadiff.config import load_config  # noqa: E402
from sadiff.experiments.m35_aggregation import aggregate  # noqa: E402
from sadiff.experiments.m35_analysis import analyze  # noqa: E402
from sadiff.experiments.m35_configs import load_m35_config  # noqa: E402
from sadiff.log_utils import get_logger  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Re-aggregate M3.5 results")
    parser.add_argument("--config", default=str(ROOT / "configs" / "m35.yaml"))
    parser.add_argument("--skip-analysis", action="store_true")
    parser.add_argument("--allow-partial", action="store_true",
                        help="allow analysis.json on an incomplete matrix (interim diagnostics only)")
    args = parser.parse_args(argv)
    os.chdir(ROOT)
    cfg = load_config(Path(args.config))
    logger = get_logger(Path(cfg["run"]["reports_dir"]) / "logs" / "m35.log")
    logger.info("re-aggregating M3.5 runs")
    output = aggregate(cfg)
    aggregated = output["aggregated"]
    print("\n=== M3.5 macro over families (mean) ===")
    metrics = ["cross_pearson", "cross_nrmse", "crps", "ci_low_crps_placeholder", "score_rmse", "detection_auroc"]
    metrics = [m for m in metrics if m != "ci_low_crps_placeholder"]
    print("method".ljust(12) + "".join(metric.rjust(16) for metric in metrics))
    for method in aggregated["methods"]:
        cells = []
        for metric in metrics:
            value = aggregated["macro"].get(method, {}).get(metric, {}).get("mean", float("nan"))
            cells.append(f"{value:16.4f}" if value == value else f"{'nan':>16s}")
        print(method.ljust(12) + "".join(cells))
    print(f"\nfailures: {len(output['failures'])}")
    if not args.skip_analysis:
        analysis = analyze(cfg, allow_partial=args.allow_partial)
        print("\n=== M3.5 verdicts ===")
        for key in ("q1_anchor", "q2_features", "q3_distillation", "q4_initialization", "q5_vs_MDN"):
            print(f"{key}: {analysis[key].get('verdict')}")
        print("situations:", analysis["situations"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
