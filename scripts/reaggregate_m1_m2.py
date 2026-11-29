# coding: utf-8
"""Re-aggregate archived M1/M2 per-run evidence with protocol-correct band definition.

Fixes from independent review:
- per-band metrics must be intersected with the informative-level mask (PROTOCOL §6.3(7));
- ``overall`` = macro-average of per-family seed means (PROTOCOL §6.3(7)), not a pooled mean.

No retraining; reads ``reports/results/{m1,m2}/<family>_s<seed>.json`` and rewrites the
summary JSON/CSV plus a compact table. Run from the ``phase2`` directory.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from sadiff.config import load_config
from sadiff.evaluation.aggregate import band_metrics_from_per_level, macro_average, mean_std

BAND_KEYS = ("cross_pearson_low", "cross_pearson_mid", "cross_pearson_high")


def _flatten(metrics: Mapping[str, Any], bands: Mapping[str, list]) -> Dict[str, Any]:
    jac = metrics["jacobian"]
    overall = jac["overall"]
    row: Dict[str, Any] = {
        "family": metrics["family"],
        "seed": int(metrics["seed"]),
        "best_step": metrics["train"]["best_step"],
        "val_total": metrics["train"]["best_val"],
        "cross_pearson": overall["cross_pearson"],
        "cross_nrmse": overall["cross_nrmse"],
        "cross_energy": overall["cross_energy"],
        "full_pearson": overall["full_pearson"],
        "score_rmse": overall["score_rmse"],
        "score_pearson": overall["score_pearson"],
        "detection_auroc": jac["detection"]["auroc"],
        "detection_auprc": jac["detection"]["auprc"],
        "n_informative": len(jac["informative_levels"]),
        "elapsed_sec": metrics.get("elapsed_sec", float("nan")),
    }
    if "density" in metrics:
        row["nll_teacher"] = metrics["density"]["nll_teacher"]
        row["nll_oracle"] = metrics["density"]["nll_oracle"]
        row["nll_gap"] = metrics["density"]["nll_gap"]
    if "train" in metrics and "val_dsm" in metrics["train"]:
        row["val_dsm"] = metrics["train"]["val_dsm"]
    per_band = band_metrics_from_per_level(jac, bands)
    for band, values in per_band.items():
        row[f"cross_pearson_{band}"] = values["cross_pearson"]
        row[f"cross_nrmse_{band}"] = values["cross_nrmse"]
    return row


def _summary(rows: List[Dict[str, Any]], families: List[str], metric_keys: List[str],
             bands: Mapping[str, list]) -> Dict[str, Any]:
    summary: Dict[str, Any] = {"rows": rows, "families": {}, "overall": {}}
    for family in families:
        family_rows = [row for row in rows if row["family"] == family]
        summary["families"][family] = {
            key: mean_std([row[key] for row in family_rows]) for key in metric_keys
        }
    summary["overall"] = {
        key: macro_average(summary["families"], families, key) for key in metric_keys
    }
    return summary


def rebuild(kind: str, config_name: str, run_name: str, extra_keys: List[str]) -> None:
    cfg = load_config(ROOT / "configs" / config_name)
    families = list(cfg["data"]["families"])
    seeds = list(cfg["run"]["seeds"])
    bands = cfg["eval"]["bands"]
    run_dir = ROOT / "reports" / "results" / kind
    rows: List[Dict[str, Any]] = []
    for family in families:
        for seed in seeds:
            import json
            metrics = json.load(open(run_dir / f"{family}_s{seed}.json", encoding="utf-8"))
            rows.append(_flatten(metrics, bands))
    base_keys = ["best_step", "cross_pearson", "cross_nrmse", "cross_energy", "full_pearson",
                 "score_rmse", "score_pearson", "detection_auroc", "detection_auprc",
                 "n_informative", *BAND_KEYS, *extra_keys]
    metric_keys = [key for key in base_keys if key in rows[0]]
    summary = _summary(rows, families, metric_keys, bands)
    (run_dir.parent / f"{run_name}_summary.json").write_text(
        __import__("json").dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    with open(run_dir.parent / f"{run_name}_summary.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print("=" * 20, run_name)
    keys = [key for key in ("cross_pearson", "cross_nrmse", "cross_energy",
                            "cross_pearson_low", "cross_pearson_mid", "cross_pearson_high",
                            "detection_auroc") if key in metric_keys]
    print("scope".ljust(10) + "".join(key.rjust(18) for key in keys))
    for scope in families + ["overall"]:
        data = summary["overall"] if scope == "overall" else summary["families"][scope]
        print(scope.ljust(10) + "".join(
            f"{data[key]['mean']:9.4f}±{data[key]['std']:.4f}".rjust(18) for key in keys))
    if "nll_gap" in metric_keys:
        print("nll_gap overall:", summary["overall"]["nll_gap"])


if __name__ == "__main__":
    rebuild("m1", "m1_teacher.yaml", "m1_teacher", ["nll_teacher", "nll_oracle", "nll_gap"])
    rebuild("m2", "m2_diffusion.yaml", "m2_diffusion", ["val_dsm"])
