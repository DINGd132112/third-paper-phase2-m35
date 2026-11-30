"""M3.5 aggregation: per-run tables, per-family mean±SD, macro averages, paired statistics.

Reads the per-run records written by ``m35_runner`` and produces:
- ``per_run.csv``: one row per (method, family, seed) with all headline metrics;
- ``aggregated.json``: per-family mean±SD and macro-over-family values;
- ``paired_tests.csv``/``paired_tests.json``: paired seed differences vs reference
  methods (exact sign-flip permutation p-value, bootstrap 95% CI, Cohen's dz, Holm);
- ``regions.json``: mixture region metrics aggregated over seeds;
- ``failures.json``: failed/missing runs.
"""

from __future__ import annotations

import csv
import itertools
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .m35_configs import ALL_METHODS, get_method

HEADLINE_METRICS: Tuple[str, ...] = (
    "cross_pearson", "cross_nrmse", "cross_energy", "full_pearson",
    "score_rmse", "score_pearson", "detection_auroc", "detection_auprc",
    "crps", "nll", "picp90", "pit_ks",
    "cross_pearson_low", "cross_pearson_mid", "cross_pearson_high",
    "cross_nrmse_low", "cross_nrmse_mid", "cross_nrmse_high",
)
EFFICIENCY_METRICS: Tuple[str, ...] = (
    "params_total", "params_trainable", "flops_per_sample_estimate",
    "train_time_sec", "eval_time_sec", "infer_ms_per_sample",
    "peak_gpu_memory_mb", "checkpoint_mb", "best_step",
)
REGION_NAMES: Tuple[str, ...] = ("peak", "interpeak", "low_density")
REGION_METRICS: Tuple[str, ...] = ("score_rmse", "jac_pearson", "jac_nrmse")


def _read_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _run_row(run_root: Path, result_root: Path, method: str, family: str, seed: int) -> Dict[str, Any]:
    run_dir = run_root / method / family / f"s{seed}"
    status = _read_json(run_dir / "run_status.json") or {}
    row: Dict[str, Any] = {"method": method, "family": family, "seed": int(seed),
                           "status": status.get("status", "missing"),
                           "stage": get_method(method).stage,
                           "method_name": get_method(method).name}
    if status.get("status") != "completed":
        return row
    test = _read_json(run_dir / "test_metrics.json") or {}
    jac = test.get("jacobian", {})
    overall = jac.get("overall", {})
    for key in HEADLINE_METRICS:
        if key in overall:
            row[key] = float(overall[key])
        elif key in jac.get("detection", {}):
            row[key] = float(jac["detection"][key])
        elif key.startswith("cross_pearson_") or key.startswith("cross_nrmse_"):
            band = key.rsplit("_", 1)[-1]
            band_values = jac.get("per_band", {}).get(band, {})
            base = key[: -len("_" + band)]
            if base in band_values:
                row[key] = float(band_values[base])
    distribution = test.get("distribution", {})
    for key in ("crps", "nll", "picp90", "pit_ks"):
        if key in distribution:
            row[key] = float(distribution[key])
    regions = test.get("regions", {})
    if regions.get("applicable"):
        for region in REGION_NAMES:
            for metric in REGION_METRICS:
                value = regions.get("regions", {}).get(region, {}).get(metric)
                if value is not None and not (isinstance(value, float) and math.isnan(value)):
                    row[f"{region}_{metric}"] = float(value)
    val = _read_json(run_dir / "val_metrics.json") or {}
    row["best_val"] = float(val.get("best_val", float("nan")))
    row["best_step"] = int(val.get("best_step", -1))
    history = val.get("history", [])
    if history:
        row["final_val_dsm"] = float(history[-1].get("val_dsm", float("nan")))
        row["steps_to_90pct_val_dsm"] = _steps_to_fraction(history, 0.90)
    efficiency = _read_json(run_dir / "efficiency.json") or {}
    budget = efficiency.get("budget", {})
    for key in EFFICIENCY_METRICS:
        if key in efficiency:
            row[key] = efficiency[key]
        elif key in budget:
            row[key] = budget[key]
    row["updates"] = budget.get("updates")
    row["batch_size"] = budget.get("batch_size")
    row["observed_samples"] = budget.get("observed_samples")
    return row


def _steps_to_fraction(history: Sequence[Mapping[str, Any]], fraction: float) -> float:
    """Updates needed to complete ``fraction`` of the total val-DSM improvement (efficiency proxy)."""
    values = [(float(h.get("step", 0.0)), float(h.get("val_dsm", float("nan")))) for h in history]
    values = [(step, value) for step, value in values if math.isfinite(value)]
    if len(values) < 2:
        return float("nan")
    first = values[0][1]
    best = min(value for _, value in values)
    threshold = first - fraction * (first - best)
    for step, value in values:
        if value <= threshold:
            return float(step)
    return float(values[-1][0])


def _mean_sd(values: Iterable[float]) -> Dict[str, float]:
    arr = np.asarray([v for v in values if v is not None and math.isfinite(float(v))], dtype=np.float64)
    if arr.size == 0:
        return {"mean": float("nan"), "sd": float("nan"), "n": 0}
    sd = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
    return {"mean": float(arr.mean()), "sd": sd, "n": int(arr.size)}


def _bootstrap_ci(diffs: np.ndarray, n_boot: int, ci: float, rng: np.random.Generator) -> Tuple[float, float]:
    n = diffs.size
    if n == 0:
        return float("nan"), float("nan")
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diffs[idx].mean(axis=1)
    alpha = (1.0 - ci) / 2.0
    return float(np.quantile(means, alpha)), float(np.quantile(means, 1.0 - alpha))


def _signflip_pvalue(diffs: np.ndarray) -> float:
    """Exact two-sided sign-flip permutation test for the mean paired difference (n <= 20)."""
    n = diffs.size
    if n == 0:
        return float("nan")
    observed = abs(float(diffs.mean()))
    if n > 20:
        # fall back to normal approximation
        se = float(diffs.std(ddof=1) / math.sqrt(n)) if n > 1 else float("nan")
        if not math.isfinite(se) or se == 0:
            return 0.0 if observed > 0 else 1.0
        from math import erfc, sqrt
        return float(erfc(observed / (se * sqrt(2.0))))
    count = 0
    total = 0
    for signs in itertools.product((1.0, -1.0), repeat=n):
        stat = abs(float((diffs * np.asarray(signs)).mean()))
        total += 1
        if stat >= observed - 1e-15:
            count += 1
    return count / total


def _holm(pvalues: Dict[str, float]) -> Dict[str, float]:
    items = sorted(((name, p) for name, p in pvalues.items() if math.isfinite(p)), key=lambda kv: kv[1])
    m = len(items)
    adjusted: Dict[str, float] = {}
    running = 0.0
    for rank, (name, p) in enumerate(items):
        value = min(1.0, p * (m - rank))
        running = max(running, value)
        adjusted[name] = running
    return adjusted


def aggregate(cfg: Mapping[str, Any], methods: Optional[Sequence[str]] = None,
              families: Optional[Sequence[str]] = None, seeds: Optional[Sequence[int]] = None,
              write: bool = True) -> Dict[str, Any]:
    run_root = Path(str(cfg["m35"]["run_root"]))
    result_root = Path(str(cfg["run"]["reports_dir"])) / "results" / "m35"
    result_root.mkdir(parents=True, exist_ok=True)
    methods = list(methods or [spec.method_id for spec in ALL_METHODS])
    families = list(families or [str(f) for f in cfg["data"]["families"]])
    seeds = [int(s) for s in (seeds or cfg["m35"]["seeds"])]
    stats_cfg = cfg["m35"]["stats"]

    rows: List[Dict[str, Any]] = []
    for method in methods:
        for family in families:
            for seed in seeds:
                rows.append(_run_row(run_root, result_root, method, family, seed))

    metric_keys = [key for key in HEADLINE_METRICS if any(key in row for row in rows)]
    metric_keys += [key for key in EFFICIENCY_METRICS if any(key in row for row in rows)]
    metric_keys += [key for key in rows[0] if key.startswith("steps_to_") or key in ("final_val_dsm",)]
    metric_keys = list(dict.fromkeys(metric_keys))

    aggregated: Dict[str, Any] = {"per_family": {}, "macro": {}, "methods": methods,
                                  "families": families, "seeds": seeds}
    for method in methods:
        family_means: Dict[str, Dict[str, Dict[str, float]]] = {}
        for family in families:
            family_rows = [row for row in rows if row["method"] == method and row["family"] == family
                           and row["status"] == "completed"]
            family_means[family] = {key: _mean_sd(row.get(key) for row in family_rows) for key in metric_keys}
        macro: Dict[str, Dict[str, float]] = {}
        for key in metric_keys:
            means = [family_means[family][key]["mean"] for family in families
                     if math.isfinite(family_means[family][key]["mean"])]
            macro[key] = _mean_sd(means)
        aggregated["per_family"][method] = family_means
        aggregated["macro"][method] = macro
    aggregated["rows"] = rows

    # region aggregates
    regions: Dict[str, Any] = {}
    for method in methods:
        family = "mixture"
        if family not in families:
            continue
        family_rows = [row for row in rows if row["method"] == method and row["family"] == family
                       and row["status"] == "completed"]
        regions[method] = {
            f"{region}_{metric}": _mean_sd(row.get(f"{region}_{metric}") for row in family_rows)
            for region in REGION_NAMES for metric in REGION_METRICS
        }
    aggregated["regions"] = regions

    # paired tests vs reference methods
    paired: Dict[str, Any] = {}
    refs = list(stats_cfg.get("reference_methods", ["A", "C", "D1"]))
    test_metrics = [m for m in ("cross_pearson", "cross_nrmse", "score_rmse", "crps", "cross_pearson_high")
                    if any(m in row for row in rows)]
    pvalues: Dict[str, Dict[str, float]] = {metric: {} for metric in test_metrics}
    rng = np.random.default_rng(20261130)
    for reference in refs:
        for method in methods:
            if method == reference:
                continue
            for family in families + ["macro"]:
                for metric in test_metrics:
                    diffs = []
                    for seed in seeds:
                        if family == "macro":
                            left = [row.get(metric) for row in rows
                                    if row["method"] == method and row["seed"] == seed and row["status"] == "completed"]
                            right = [row.get(metric) for row in rows
                                     if row["method"] == reference and row["seed"] == seed and row["status"] == "completed"]
                            if not left or not right:
                                continue
                            value = float(np.nanmean(left)) - float(np.nanmean(right))
                        else:
                            lrows = [row.get(metric) for row in rows
                                     if row["method"] == method and row["family"] == family and row["seed"] == seed]
                            rrows = [row.get(metric) for row in rows
                                     if row["method"] == reference and row["family"] == family and row["seed"] == seed]
                            if not lrows or not rrows:
                                continue
                            value = float(lrows[0]) - float(rrows[0])
                        if value is not None and math.isfinite(value):
                            diffs.append(value)
                    if not diffs:
                        continue
                    arr = np.asarray(diffs, dtype=np.float64)
                    lo, hi = _bootstrap_ci(arr, int(stats_cfg.get("bootstrap", 10000)),
                                           float(stats_cfg.get("ci", 0.95)), rng)
                    p = _signflip_pvalue(arr)
                    key = f"{method}_vs_{reference}"
                    entry = paired.setdefault(key, {})
                    family_key = family
                    sd = float(arr.std(ddof=1)) if arr.size > 1 else float("nan")
                    entry[family_key] = entry.get(family_key, {})
                    entry[family_key][metric] = {
                        "mean_diff": float(arr.mean()), "ci_low": lo, "ci_high": hi,
                        "p_value": p, "n": int(arr.size),
                        "cohen_dz": float(arr.mean() / sd) if math.isfinite(sd) and sd > 0 else float("nan"),
                    }
                    if family == "macro":
                        pvalues[metric][key] = p
    holm = {metric: _holm(values) for metric, values in pvalues.items()}
    for key in paired:
        for family_key in paired[key]:
            for metric in paired[key][family_key]:
                if family_key == "macro" and metric in holm and key in holm[metric]:
                    paired[key][family_key][metric]["p_holm"] = holm[metric][key]

    failures = [row for row in rows if row["status"] != "completed"]

    output = {"aggregated": aggregated, "paired": paired, "holm": holm,
              "failures": failures, "metric_keys": metric_keys}
    if write:
        write_json(result_root / "aggregated.json", aggregated)
        write_json(result_root / "paired_tests.json", {"paired": paired, "holm": holm, "failures": failures})
        _write_rows_csv(result_root / "per_run.csv", rows)
        _write_paired_csv(result_root / "paired_tests.csv", paired)
        (result_root / "failures.json").write_text(json.dumps(failures, indent=2, ensure_ascii=False),
                                                   encoding="utf-8")
    return output


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=_default), encoding="utf-8")


def _default(value: Any) -> Any:
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(type(value))


def _write_rows_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    keys: List[str] = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _write_paired_csv(path: Path, paired: Mapping[str, Any]) -> None:
    rows = []
    for key, families in paired.items():
        for family, metrics in families.items():
            for metric, values in metrics.items():
                rows.append({"comparison": key, "family": family, "metric": metric,
                             **{k: values.get(k) for k in
                                ("mean_diff", "ci_low", "ci_high", "p_value", "p_holm", "n", "cohen_dz")}})
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
