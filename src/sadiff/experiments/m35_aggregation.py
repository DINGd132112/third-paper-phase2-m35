"""M3.5 aggregation: per-run tables, per-family mean±SD, macro averages, paired statistics.

Reads the per-run records written by ``m35_runner`` and produces:
- ``per_run.csv``: one row per (method, family, seed) with all headline metrics;
- ``aggregated.json``: per-family mean±SD and macro-over-family values;
- ``paired_tests.csv/.json``: paired seed differences vs reference methods
  (exact sign-flip permutation p-value, bootstrap 95% CI, Cohen's dz, Holm);
- ``regions.json``: mixture region metrics aggregated over seeds;
- ``failures.json``: failed/missing runs.

Robustness rules: only ``status == completed`` rows are used; incomplete/failed runs
are reported with their available sample sizes and never silently dropped from the
failure list. Teacher training cost is attached to every method that needs a teacher.
"""

from __future__ import annotations

import csv
import hashlib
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
    "crps", "crps_closed", "nll", "anchor_nll", "picp90", "picp90_closed", "pit_ks",
    "score_gap_rmse", "score_gap_nrmse",
    "cross_pearson_low", "cross_pearson_mid", "cross_pearson_high",
    "cross_nrmse_low", "cross_nrmse_mid", "cross_nrmse_high",
)
EFFICIENCY_METRICS: Tuple[str, ...] = (
    "params_total", "params_trainable", "flops_per_sample_estimate",
    "train_time_sec", "teacher_train_time_sec", "total_train_time_sec", "eval_time_sec",
    "infer_ms_per_sample", "peak_gpu_memory_mb", "checkpoint_mb", "best_step",
)
EXTRA_KEYS: Tuple[str, ...] = (
    "initial_val_dsm", "matched_target_trainable", "matched_trainable", "attention_width",
    "match_gap", "beta", "joint_finetune_steps", "freeze_encoder", "use_original_condition",
    "end_to_end",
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


def _finite(value: Any) -> bool:
    try:
        return value is not None and math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def stable_seed(*parts: Any) -> int:
    """Deterministic RNG seed independent of Python hash randomisation."""
    digest = hashlib.sha256("|".join(str(part) for part in parts).encode("utf-8")).hexdigest()
    return int(digest[:8], 16)


def _run_row(run_root: Path, method: str, family: str, seed: int) -> Dict[str, Any]:
    run_dir = run_root / method / family / f"s{seed}"
    status = _read_json(run_dir / "run_status.json") or {}
    spec = get_method(method)
    row: Dict[str, Any] = {"method": method, "family": family, "seed": int(seed),
                           "status": status.get("status", "missing"),
                           "stage": spec.stage, "method_name": spec.name,
                           "needs_teacher": bool(spec.needs_teacher)}
    if status.get("status") != "completed":
        row["error"] = status.get("error")
        return row
    test = _read_json(run_dir / "test_metrics.json") or {}
    jac = test.get("jacobian", {})
    overall = jac.get("overall", {})
    for key in HEADLINE_METRICS:
        if key in overall:
            row[key] = float(overall[key])
        elif key.startswith("detection_") and key[len("detection_"):] in jac.get("detection", {}):
            row[key] = float(jac["detection"][key[len("detection_"):]])
        elif key in ("crps", "crps_closed", "nll", "anchor_nll", "picp90", "picp90_closed", "pit_ks"):
            distribution = test.get("distribution", {})
            if key in distribution:
                row[key] = float(distribution[key])
        elif key in ("score_gap_rmse", "score_gap_nrmse"):
            gap = test.get("score_gap", {})
            source = "score_rmse_vs_reference" if key == "score_gap_rmse" else "score_nrmse_vs_reference"
            if source in gap:
                row[key] = float(gap[source])
        elif key.startswith(("cross_pearson_", "cross_nrmse_")):
            band = key.rsplit("_", 1)[-1]
            base = key[: -len("_" + band)]
            band_values = jac.get("per_band", {}).get(band, {})
            if base in band_values:
                row[key] = float(band_values[base])
    regions = test.get("regions", {})
    if regions.get("applicable"):
        for region in REGION_NAMES:
            for metric in REGION_METRICS:
                value = regions.get("regions", {}).get(region, {}).get(metric)
                if _finite(value):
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
    extra = efficiency.get("extra", {})
    for key in EXTRA_KEYS:
        if key in extra:
            row[key] = extra[key]
    # analytic MDN arms (D0/A0/D1) are frozen wrappers at evaluation time, but the MDN was trained
    if method in ("D0", "A0", "D1") and row.get("params_trainable") == 0:
        row["params_trainable"] = row.get("params_total")
    report = extra.get("transfer_report") if isinstance(extra.get("transfer_report"), dict) else None
    if report:
        row["transferred_params"] = report.get("num_transferred")
        row["transfer_ratio"] = report.get("ratio")
    return row


def _steps_to_fraction(history: Sequence[Mapping[str, Any]], fraction: float) -> float:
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
    arr = np.asarray([float(v) for v in values if _finite(v)], dtype=np.float64)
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
        se = float(diffs.std(ddof=1) / math.sqrt(n)) if n > 1 else float("nan")
        if not math.isfinite(se) or se == 0:
            return 0.0 if observed > 0 else 1.0
        from math import erfc, sqrt
        return float(erfc(observed / (se * sqrt(2.0))))
    count, total = 0, 0
    for signs in itertools.product((1.0, -1.0), repeat=n):
        total += 1
        if abs(float((diffs * np.asarray(signs)).mean())) >= observed - 1e-15:
            count += 1
    return count / total


def _holm(pvalues: Mapping[str, float]) -> Dict[str, float]:
    items = sorted(((name, p) for name, p in pvalues.items() if math.isfinite(p)), key=lambda kv: kv[1])
    adjusted: Dict[str, float] = {}
    running = 0.0
    for rank, (name, p) in enumerate(items):
        value = min(1.0, p * (len(items) - rank))
        running = max(running, value)
        adjusted[name] = running
    return adjusted


def _completed(rows: Sequence[Mapping[str, Any]], method: str, family: str) -> List[Mapping[str, Any]]:
    return [row for row in rows if row["method"] == method and row["family"] == family
            and row.get("status") == "completed"]


def _paired_diffs(rows: Sequence[Mapping[str, Any]], a: str, b: str, metric: str,
                  family: str) -> np.ndarray:
    out: List[float] = []
    seeds = sorted({int(row["seed"]) for row in rows})
    for seed in seeds:
        va = [row.get(metric) for row in rows
              if row["method"] == a and row["family"] == family and int(row["seed"]) == seed
              and row.get("status") == "completed"]
        vb = [row.get(metric) for row in rows
              if row["method"] == b and row["family"] == family and int(row["seed"]) == seed
              and row.get("status") == "completed"]
        if not va or not vb:
            continue
        if not _finite(va[0]) or not _finite(vb[0]):
            continue
        out.append(float(va[0]) - float(vb[0]))
    return np.asarray(out, dtype=np.float64)


def _compare(rows: Sequence[Mapping[str, Any]], a: str, b: str, metric: str, family: str,
             bootstrap: int = 10000, ci: float = 0.95,
             families: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    if family == "macro":
        if not families:
            raise ValueError("macro comparison requires the list of families")
        diffs = _paired_series(rows, a, b, metric, "macro", families)
    else:
        diffs = _paired_diffs(rows, a, b, metric, family)
    if diffs.size == 0:
        return {"mean_diff": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"),
                "p_value": float("nan"), "n": 0, "cohen_dz": float("nan")}
    rng = np.random.default_rng(stable_seed(a, b, metric, family))
    lo, hi = _bootstrap_ci(diffs, bootstrap, ci, rng)
    sd = float(diffs.std(ddof=1)) if diffs.size > 1 else float("nan")
    return {"mean_diff": float(diffs.mean()), "ci_low": lo, "ci_high": hi,
            "p_value": _signflip_pvalue(diffs), "n": int(diffs.size),
            "cohen_dz": float(diffs.mean() / sd) if math.isfinite(sd) and sd > 0 else float("nan")}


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
                rows.append(_run_row(run_root, method, family, seed))

    # attach teacher training cost to teacher-dependent methods
    teacher_times: Dict[Tuple[str, int], float] = {}
    for row in rows:
        if row["method"] == "D0" and row.get("status") == "completed":
            teacher_times[(row["family"], int(row["seed"]))] = float(row.get("train_time_sec", float("nan")))
    for row in rows:
        if row.get("status") != "completed":
            continue
        time = teacher_times.get((row["family"], int(row["seed"])), 0.0)
        teacher_time = time if row.get("needs_teacher") else 0.0
        row["teacher_train_time_sec"] = teacher_time
        train_time = row.get("train_time_sec", float("nan"))
        row["total_train_time_sec"] = (float(train_time) + teacher_time) if _finite(train_time) else float("nan")

    metric_keys: List[str] = []
    for key in HEADLINE_METRICS + EFFICIENCY_METRICS:
        if any(key in row for row in rows):
            metric_keys.append(key)
    for key in list(EXTRA_KEYS) + ["transferred_params", "transfer_ratio"]:
        if any(key in row for row in rows):
            metric_keys.append(key)
    metric_keys += [key for key in ("final_val_dsm", "steps_to_90pct_val_dsm")
                    if any(key in row for row in rows)]
    metric_keys = list(dict.fromkeys(metric_keys))

    aggregated: Dict[str, Any] = {"per_family": {}, "macro": {}, "methods": methods,
                                  "families": families, "seeds": seeds}
    for method in methods:
        family_means: Dict[str, Dict[str, Dict[str, float]]] = {}
        for family in families:
            family_rows = _completed(rows, method, family)
            family_means[family] = {key: _mean_sd(row.get(key) for row in family_rows) for key in metric_keys}
        macro: Dict[str, Dict[str, float]] = {}
        for key in metric_keys:
            means = [family_means[family][key]["mean"] for family in families
                     if math.isfinite(family_means[family][key]["mean"])]
            macro[key] = _mean_sd(means)
        aggregated["per_family"][method] = family_means
        aggregated["macro"][method] = macro
    aggregated["rows"] = rows

    regions: Dict[str, Any] = {}
    for method in methods:
        family_rows = _completed(rows, method, "mixture")
        if not family_rows:
            continue
        regions[method] = {
            f"{region}_{metric}": _mean_sd(row.get(f"{region}_{metric}") for row in family_rows)
            for region in REGION_NAMES for metric in REGION_METRICS
        }
    aggregated["regions"] = regions

    # paired tests vs reference methods (macro aggregation = mean over families per seed)
    paired: Dict[str, Any] = {}
    refs = list(stats_cfg.get("reference_methods", ["A", "C", "D1"]))
    test_metrics = [m for m in ("cross_pearson", "cross_nrmse", "score_rmse", "crps", "cross_pearson_high")
                    if any(m in row for row in rows)]
    pvalues: Dict[str, Dict[str, float]] = {metric: {} for metric in test_metrics}
    bootstrap = int(stats_cfg.get("bootstrap", 10000))
    ci = float(stats_cfg.get("ci", 0.95))
    for reference in refs:
        for method in methods:
            if method == reference:
                continue
            for family in families + ["macro"]:
                for metric in test_metrics:
                    diffs = _paired_series(rows, method, reference, metric, family, families)
                    if diffs.size == 0:
                        continue
                    rng = np.random.default_rng(stable_seed(method, reference, metric, family))
                    lo, hi = _bootstrap_ci(diffs, bootstrap, ci, rng)
                    sd = float(diffs.std(ddof=1)) if diffs.size > 1 else float("nan")
                    key = f"{method}_vs_{reference}"
                    entry = paired.setdefault(key, {}).setdefault(family, {})
                    entry[metric] = {
                        "mean_diff": float(diffs.mean()), "ci_low": lo, "ci_high": hi,
                        "p_value": _signflip_pvalue(diffs), "n": int(diffs.size),
                        "cohen_dz": float(diffs.mean() / sd) if math.isfinite(sd) and sd > 0 else float("nan"),
                    }
                    if family == "macro":
                        pvalues[metric][key] = entry[metric]["p_value"]
    holm = {metric: _holm(values) for metric, values in pvalues.items()}
    for key in paired:
        for family_key, metrics in paired[key].items():
            for metric, values in metrics.items():
                if family_key == "macro" and metric in holm and key in holm[metric]:
                    values["p_holm"] = holm[metric][key]

    failures = [row for row in rows if row.get("status") != "completed"]

    output = {"aggregated": aggregated, "paired": paired, "holm": holm,
              "failures": failures, "metric_keys": metric_keys}
    if write:
        write_json(result_root / "aggregated.json", aggregated)
        write_json(result_root / "paired_tests.json", {"paired": paired, "holm": holm, "failures": failures})
        _write_rows_csv(result_root / "per_run.csv", rows)
        _write_paired_csv(result_root / "paired_tests.csv", paired)
        (result_root / "failures.json").write_text(json.dumps(failures, indent=2, ensure_ascii=False,
                                                              default=_default), encoding="utf-8")
    return output


def _paired_series(rows: Sequence[Mapping[str, Any]], a: str, b: str, metric: str, family: str,
                   families: Sequence[str]) -> np.ndarray:
    """Paired differences; for ``family == 'macro'`` average the per-family metrics within each seed."""
    if family != "macro":
        return _paired_diffs(rows, a, b, metric, family)
    out: List[float] = []
    seeds = sorted({int(row["seed"]) for row in rows})
    for seed in seeds:
        left = [row.get(metric) for row in rows
                if row["method"] == a and int(row["seed"]) == seed and row.get("status") == "completed"
                and row["family"] in families and _finite(row.get(metric))]
        right = [row.get(metric) for row in rows
                 if row["method"] == b and int(row["seed"]) == seed and row.get("status") == "completed"
                 and row["family"] in families and _finite(row.get(metric))]
        if not left or not right:
            continue
        out.append(float(np.mean(left)) - float(np.mean(right)))
    return np.asarray(out, dtype=np.float64)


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
