# coding: utf-8
"""Re-aggregate M3 arms from archived per-run records (no retraining) + Q1-Q3 verdicts.

Fixes from independent review:
- detection metrics read from ``jacobian.detection``;
- per-band metrics intersected with the informative-level mask;
- Q1-Q3 overall verdicts use the "three-family consistency" rule (PROTOCOL §6.4);
- Q3 teacher-quality gate uses **Validation** teacher metrics (evaluated from saved
  frozen teacher checkpoints), never Test.

Run from the ``phase2`` directory:

    python scripts/reaggregate_m3.py [--skip-teacher-val]
"""

from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch

from sadiff.config import load_config
from sadiff.experiments import m3
from sadiff.reproducibility import load_json, resolve_device, resolve_dtype, write_json


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "m3_jacobian.yaml"))
    parser.add_argument("--skip-teacher-val", action="store_true")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    cfg = load_config(Path(args.config))
    families = list(cfg["data"]["families"])
    seeds = list(cfg["run"]["seeds"])
    device = resolve_device(args.device or cfg["run"]["device"])
    dtype = resolve_dtype(cfg["run"]["dtype"])

    out_dir = ROOT / "reports" / "results" / "m3"
    val_dir = out_dir / "teacher_val"
    val_dir.mkdir(parents=True, exist_ok=True)
    teacher_val_records = {}
    for family in families:
        for seed in seeds:
            path = val_dir / f"{family}_s{seed}.json"
            if args.skip_teacher_val and path.exists():
                teacher_val_records[f"{family}_s{seed}"] = load_json(path)
                continue
            pattern = str(ROOT / "artifacts" / "runs" / f"*_s{seed}_*_m3_{family}" / "teacher.pt")
            candidates = sorted(glob.glob(pattern))
            if not candidates:
                raise FileNotFoundError(f"no teacher checkpoint for {family} seed {seed}: {pattern}")
            if len(candidates) > 1:
                print(f"WARNING: {len(candidates)} teacher checkpoints for {family} seed {seed}; "
                      f"using the most recent: {candidates[-1]}")
            record = m3.evaluate_saved_teacher(cfg, family, seed, device, dtype, Path(candidates[-1]))
            write_json(path, record)
            teacher_val_records[f"{family}_s{seed}"] = record
            print(f"teacher val evaluated: {family} s{seed} crossP="
                  f"{record['jacobian']['overall']['cross_pearson']:.4f}")

    result = m3.aggregate_saved(cfg, families, seeds, device, dtype,
                                teacher_val_records=teacher_val_records)
    summary = result["summary"]
    print("\n=== M3 arms (Test), overall macro over families ===")
    keys = ["cross_pearson", "cross_nrmse", "cross_energy", "detection_auroc"]
    print("arm ".ljust(6) + "".join(key.rjust(18) for key in keys))
    for arm_key in ("A", "B", "C", "D"):
        overall = summary["arms"][arm_key]["overall"]
        print(arm_key.ljust(6) + "".join(
            f"{overall[key]['mean']:9.4f}±{overall[key]['std']:.4f}".rjust(18) for key in keys))
    overall_teacher = summary["teacher_gate"]["overall"]
    print("teacher(val) crossP=", round(overall_teacher["cross_pearson"]["mean"], 4))
    print("\nQ2 improvement fraction:", summary["q2_improvement_fraction"])
    print("Q3 gain ratio:", summary["q3_gain_ratio"])
    print("verdicts:", summary["verdicts"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
