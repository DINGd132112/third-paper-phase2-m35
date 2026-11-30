# coding: utf-8
"""CLI: independent M3.5 analysis (Q1-Q6 verdicts, situations, efficiency, failures)."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sadiff.config import load_config  # noqa: E402
from sadiff.experiments.m35_analysis import analyze  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Analyze M3.5 results")
    parser.add_argument("--config", default=str(ROOT / "configs" / "m35.yaml"))
    parser.add_argument("--allow-partial", action="store_true",
                        help="allow analysis.json on an incomplete matrix (interim diagnostics only)")
    args = parser.parse_args(argv)
    os.chdir(ROOT)
    cfg = load_config(Path(args.config))
    analysis = analyze(cfg, allow_partial=args.allow_partial)
    print(json.dumps({key: analysis[key].get("verdict") for key in
                      ("q1_anchor", "q2_features", "q3_distillation", "q4_initialization", "q5_vs_MDN")},
                     indent=2))
    print("best_hybrid:", analysis["best_hybrid"])
    print("situations:", analysis["situations"])
    print("outputs:", Path(cfg["run"]["reports_dir"]) / "results" / "m35" / "analysis.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
