"""M3.5 analysis: pre-registered Q1-Q6 verdicts, situation labels, efficiency and failures.

All gates follow ``docs/M35_PROTOCOL_ADDENDUM.md`` (v1.1):
- significance = Holm-adjusted p < alpha, paired n >= min_n, and bootstrap CI effect in
  the pre-registered direction;
- Q1 additionally requires: mixture cross-NRMSE improvement >= threshold,
  CRPS paired 95% CI upper bound < +5% of arm-A CRPS (no degradation), and cost ratio <= 3x;
- Q2 additionally requires: mixture-level improvement, B3 degradation (features needed),
  and the parameter-matched control A_wide not explaining the gain;
- Q3: distillation only counts if the student significantly beats A and beats D1;
  matching/worse-than-D1 is labelled efficiency/fit gain only; the student-teacher
  score gap is reported as a copying diagnostic;
- Q5: best hybrid vs D1 with paired tests; failing to beat D1 means MDN remains best.

Consumes ``aggregated.json`` (+ run rows) and writes ``analysis.json`` and
``analysis_tables.md``. Never reinterprets results to rescue the hypothesis.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .m35_aggregation import (
    EFFICIENCY_METRICS,
    HEADLINE_METRICS,
    REGION_METRICS,
    REGION_NAMES,
    _bootstrap_ci,
    _compare,
    _completed,
    _holm,
    _mean_sd,
    _paired_diffs,
    _paired_series,
    _signflip_pvalue,
    _steps_to_fraction,
)
from .m35_configs import ALL_METHODS, get_method

METRIC_DIRECTION = {
    "cross_pearson": 1, "cross_nrmse": -1, "cross_energy": 0,
    "full_pearson": 1, "score_rmse": -1, "score_pearson": 1,
    "detection_auroc": 1, "crps": -1, "picp90": 0, "nll": -1,
    "cross_pearson_high": 1, "cross_pearson_low": 1, "cross_pearson_mid": 1,
}
DEFAULT_CRITERIA = {
    "alpha": 0.05,
    "min_n": 8,
    "q1_mixture_nrmse_improvement": 0.20,
    "q1_crps_ci_lower_rel": -0.05,
    "q1_cost_ratio_max": 3.0,
    "q5_min_effect": 0.0,
}


def _load(path: Path) -> Optional[Any]:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _criteria(cfg: Mapping[str, Any]) -> Dict[str, float]:
    merged = dict(DEFAULT_CRITERIA)
    merged.update({k: v for k, v in cfg["m35"]["stats"].get("criteria", {}).items()})
    return merged


def _holm_block(comparisons: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    pvalues = {name: values.get("p_value", float("nan")) for name, values in comparisons.items()}
    adjusted = _holm(pvalues)
    for name, value in adjusted.items():
        comparisons[name]["p_holm"] = value
    return comparisons


def _sig(comparison: Mapping[str, Any], direction: int, criteria: Mapping[str, float]) -> bool:
    if not comparison or not math.isfinite(comparison.get("p_value", float("nan"))):
        return False
    p_value = comparison.get("p_holm", comparison.get("p_value", float("nan")))
    if not math.isfinite(p_value) or p_value >= float(criteria["alpha"]):
        return False
    if int(comparison.get("n", 0)) < int(criteria["min_n"]):
        return False
    if direction > 0:
        return comparison["ci_low"] > 0.0
    if direction < 0:
        return comparison["ci_high"] < 0.0
    return comparison["ci_low"] > 0.0 or comparison["ci_high"] < 0.0


def _macro(aggregated: Mapping[str, Any], method: str, metric: str, families: Sequence[str]) -> float:
    macro = aggregated.get("macro", {}).get(method, {}).get(metric, {})
    if math.isfinite(macro.get("mean", float("nan"))):
        return float(macro["mean"])
    values = [aggregated["per_family"][method][family][metric]["mean"] for family in families
              if metric in aggregated["per_family"].get(method, {}).get(family, {})]
    values = [v for v in values if math.isfinite(v)]
    return float(np.mean(values)) if values else float("nan")


def _family_metric(aggregated: Mapping[str, Any], method: str, metric: str, family: str) -> float:
    entry = aggregated.get("per_family", {}).get(method, {}).get(family, {}).get(metric, {})
    return float(entry.get("mean", float("nan")))


def _cost_ratio(aggregated: Mapping[str, Any], method: str, families: Sequence[str], reference: str = "A") -> float:
    numerator = _macro(aggregated, method, "total_train_time_sec", families)
    denominator = _macro(aggregated, reference, "total_train_time_sec", families)
    if not math.isfinite(numerator) or not math.isfinite(denominator) or denominator <= 0:
        return float("nan")
    return numerator / denominator


def _convergence(rows: Sequence[Mapping[str, Any]], method: str, reference: str,
                 families: Sequence[str], criteria: Mapping[str, float]) -> Dict[str, Any]:
    metric = "steps_to_90pct_val_dsm"
    diffs = []
    seeds = sorted({int(row["seed"]) for row in rows})
    for seed in seeds:
        left = [row.get(metric) for row in rows
                if row["method"] == method and int(row["seed"]) == seed and row.get("status") == "completed"
                and row["family"] in families and _finite(row.get(metric))]
        right = [row.get(metric) for row in rows
                 if row["method"] == reference and int(row["seed"]) == seed and row.get("status") == "completed"
                 and row["family"] in families and _finite(row.get(metric))]
        if left and right:
            diffs.append(float(np.mean(left)) - float(np.mean(right)))
    arr = np.asarray(diffs, dtype=np.float64)
    if arr.size == 0:
        return {"metric": metric, "n": 0}
    rng = np.random.default_rng(int(hashlib.sha256(f"{method}|{reference}|conv".encode()).hexdigest()[:8], 16))
    lo, hi = _bootstrap_ci(arr, 10000, 0.95, rng)
    faster = bool(hi < 0.0 and _signflip_pvalue(arr) < float(criteria["alpha"]) and arr.size >= int(criteria["min_n"]))
    return {"metric": metric, "n": int(arr.size), "mean_diff": float(arr.mean()),
            "median_diff": float(np.median(arr)), "ci_low": lo, "ci_high": hi,
            "p_value": _signflip_pvalue(arr), "faster": faster}


def _finite(value: Any) -> bool:
    try:
        return value is not None and math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def analyze(cfg: Mapping[str, Any], write: bool = True, allow_partial: bool = False) -> Dict[str, Any]:
    result_root = Path(str(cfg["run"]["reports_dir"])) / "results" / "m35"
    aggregated_doc = _load(result_root / "aggregated.json")
    if aggregated_doc is None:
        raise FileNotFoundError("aggregated.json missing; run reaggregate_m35.py first")
    paired_doc = _load(result_root / "paired_tests.json") or {}
    failures = _load(result_root / "failures.json") or []
    rows: List[Mapping[str, Any]] = aggregated_doc["rows"]
    families = list(aggregated_doc["families"])
    methods = list(aggregated_doc["methods"])
    seeds = list(aggregated_doc.get("seeds", cfg["m35"]["seeds"]))
    expected_runs = len(ALL_METHODS) * len(families) * len(seeds)
    completed_runs = sum(1 for row in rows if row.get("status") == "completed")
    matrix_complete = completed_runs >= expected_runs
    if not matrix_complete and not allow_partial:
        raise RuntimeError(
            f"M3.5 matrix incomplete: {completed_runs}/{expected_runs} runs completed; "
            "wait for the formal runs to finish or call analyze(..., allow_partial=True) "
            "for an interim diagnostic (never used as final evidence)."
        )
    bootstrap = int(cfg["m35"]["stats"].get("bootstrap", 10000))
    ci_level = float(cfg["m35"]["stats"].get("ci", 0.95))
    criteria = _criteria(cfg)

    def compare(a: str, b: str, metric: str, family: str) -> Dict[str, Any]:
        return _compare(rows, a, b, metric, family, bootstrap, ci_level, families)

    direction = lambda metric: METRIC_DIRECTION.get(metric, 1)

    ranking = {}
    for metric in ("cross_pearson", "cross_nrmse", "crps", "score_rmse", "score_gap_rmse"):
        entries = []
        for method in methods:
            value = _macro(aggregated_doc, method, metric, families)
            if math.isfinite(value):
                entries.append([method, float(value)])
        entries.sort(key=lambda kv: kv[1], reverse=(direction(metric) > 0))
        ranking[metric] = entries

    hybrid_methods = [m for m in ("E", "F", "G", "H") if m in methods]

    def best_hybrid(metric: str, family: str = "macro") -> Optional[str]:
        candidates = []
        for method in hybrid_methods:
            value = (_macro(aggregated_doc, method, metric, families) if family == "macro"
                     else _family_metric(aggregated_doc, method, metric, family))
            if math.isfinite(value):
                candidates.append((method, value))
        if not candidates:
            return None
        candidates.sort(key=lambda kv: kv[1], reverse=(direction(metric) > 0))
        return candidates[0][0]

    best = {
        "cross_pearson": best_hybrid("cross_pearson"),
        "cross_nrmse": best_hybrid("cross_nrmse"),
        "mixture_cross_pearson": best_hybrid("cross_pearson", "mixture") if "mixture" in families else None,
        "mixture_cross_nrmse": best_hybrid("cross_nrmse", "mixture") if "mixture" in families else None,
    }
    best_overall = best["cross_pearson"]

    # ---------------- Q1: MDN Anchor (E) ----------------
    q1: Dict[str, Any] = {"comparisons": {}, "criteria": {}, "verdict": "not_supported"}
    if "E" in methods and "A" in methods:
        comparisons = {
            "E_vs_A_cross_pearson_macro": compare("E", "A", "cross_pearson", "macro"),
            "E_vs_A_cross_nrmse_macro": compare("E", "A", "cross_nrmse", "macro"),
            "E_vs_A_crps_macro": compare("E", "A", "crps", "macro"),
            "E_vs_A_score_rmse_macro": compare("E", "A", "score_rmse", "macro"),
        }
        if "C" in methods:
            comparisons["E_vs_C_cross_pearson_macro"] = compare("E", "C", "cross_pearson", "macro")
        if "mixture" in families:
            comparisons["E_vs_A_cross_pearson_mixture"] = compare("E", "A", "cross_pearson", "mixture")
            comparisons["E_vs_A_cross_nrmse_mixture"] = compare("E", "A", "cross_nrmse", "mixture")
        q1["comparisons"] = _holm_block(comparisons)
        beat_a = _sig(q1["comparisons"]["E_vs_A_cross_pearson_macro"], 1, criteria)
        beat_c = _sig(q1["comparisons"].get("E_vs_C_cross_pearson_macro", {}), 1, criteria)
        mixture_gain = float("nan")
        if "mixture" in families:
            a_nrmse = _family_metric(aggregated_doc, "A", "cross_nrmse", "mixture")
            e_nrmse = _family_metric(aggregated_doc, "E", "cross_nrmse", "mixture")
            if math.isfinite(a_nrmse) and a_nrmse > 0 and math.isfinite(e_nrmse):
                mixture_gain = (a_nrmse - e_nrmse) / a_nrmse
        crps_ok = False
        crps_diff = q1["comparisons"].get("E_vs_A_crps_macro", {})
        a_crps = _macro(aggregated_doc, "A", "crps", families)
        if math.isfinite(a_crps) and a_crps > 0 and _finite(crps_diff.get("ci_high")):
            # "not degraded": the upper 95% bound of (E - A) CRPS stays below +5% of arm-A CRPS
            degradation_bound = -float(criteria["q1_crps_ci_lower_rel"])
            crps_ok = (crps_diff["ci_high"] / a_crps) < degradation_bound
        cost_ratio = _cost_ratio(aggregated_doc, "E", families)
        cost_ok = math.isfinite(cost_ratio) and cost_ratio <= float(criteria["q1_cost_ratio_max"])
        mixture_ok = math.isfinite(mixture_gain) and mixture_gain >= float(criteria["q1_mixture_nrmse_improvement"])
        q1.update({
            "beat_A": bool(beat_a), "beat_C": bool(beat_c),
            "mixture_nrmse_improvement": mixture_gain, "mixture_ok": bool(mixture_ok),
            "crps_ci_ok": bool(crps_ok), "cost_ratio_vs_A": cost_ratio, "cost_ok": bool(cost_ok),
        })
        q1["criteria"] = {
            "mixture_nrmse_improvement_min": float(criteria["q1_mixture_nrmse_improvement"]),
            "crps_ci_lower_rel": float(criteria["q1_crps_ci_lower_rel"]),
            "cost_ratio_max": float(criteria["q1_cost_ratio_max"]),
        }
        if beat_a and beat_c and mixture_ok and crps_ok and cost_ok:
            q1["verdict"] = "supported_anchor"
        elif beat_a:
            q1["verdict"] = "improves_diffusion_only"

    # ---------------- Q2: MDN features (F) ----------------
    q2: Dict[str, Any] = {"comparisons": {}, "verdict": "not_supported"}
    if "F" in methods and "A" in methods:
        comparisons = {
            "F_vs_A_cross_pearson_macro": compare("F", "A", "cross_pearson", "macro"),
            "F_vs_A_score_rmse_macro": compare("F", "A", "score_rmse", "macro"),
            "F_vs_A_crps_macro": compare("F", "A", "crps", "macro"),
        }
        if "mixture" in families:
            comparisons["F_vs_A_cross_pearson_mixture"] = compare("F", "A", "cross_pearson", "mixture")
        if "B3" in methods:
            comparisons["F_vs_B3_cross_pearson_macro"] = compare("F", "B3", "cross_pearson", "macro")
            comparisons["B3_vs_A_cross_pearson_macro"] = compare("B3", "A", "cross_pearson", "macro")
        if "A_wide" in methods:
            comparisons["A_wide_vs_A_cross_pearson_macro"] = compare("A_wide", "A", "cross_pearson", "macro")
            comparisons["F_vs_A_wide_cross_pearson_macro"] = compare("F", "A_wide", "cross_pearson", "macro")
        q2["comparisons"] = _holm_block(comparisons)
        beat_a = _sig(q2["comparisons"]["F_vs_A_cross_pearson_macro"], 1, criteria)
        mixture_ok = True if "mixture" not in families else _sig(
            q2["comparisons"].get("F_vs_A_cross_pearson_mixture", {}), 1, criteria)
        features_required = ("F_vs_B3_cross_pearson_macro" in q2["comparisons"]
                             and _sig(q2["comparisons"]["F_vs_B3_cross_pearson_macro"], 1, criteria)
                             and not _sig(q2["comparisons"].get("B3_vs_A_cross_pearson_macro", {}), 1, criteria))
        capacity_controlled = None
        wide_key = "A_wide_vs_A_cross_pearson_macro"
        if wide_key in q2["comparisons"]:
            wide_compare = q2["comparisons"][wide_key]
            if int(wide_compare.get("n", 0)) >= int(criteria["min_n"]):
                capacity_controlled = not _sig(wide_compare, 1, criteria)
        q2.update({"beat_A": bool(beat_a), "mixture_improved": bool(mixture_ok),
                   "features_required": bool(features_required),
                   "capacity_controlled": capacity_controlled})
        if capacity_controlled is None:
            q2["verdict"] = "improves_diffusion_only" if beat_a else "not_supported"
            q2["pending"] = "A_wide ablation not available or paired n < min_n"
        elif beat_a and mixture_ok and features_required and capacity_controlled:
            q2["verdict"] = "supported_features"
        elif beat_a:
            q2["verdict"] = "improves_diffusion_only"

    # ---------------- Q3: Distillation (G) ----------------
    q3: Dict[str, Any] = {"comparisons": {}, "verdict": "not_supported"}
    if "G" in methods and "A" in methods:
        comparisons = {
            "G_vs_A_cross_pearson_macro": compare("G", "A", "cross_pearson", "macro"),
            "G_vs_A_score_rmse_macro": compare("G", "A", "score_rmse", "macro"),
            "G_vs_A_cross_nrmse_macro": compare("G", "A", "cross_nrmse", "macro"),
            "G_vs_A_crps_macro": compare("G", "A", "crps", "macro"),
        }
        if "D1" in methods:
            comparisons["G_vs_D1_cross_pearson_macro"] = compare("G", "D1", "cross_pearson", "macro")
            comparisons["G_vs_D1_cross_nrmse_macro"] = compare("G", "D1", "cross_nrmse", "macro")
        q3["comparisons"] = _holm_block(comparisons)
        better_a = (_sig(q3["comparisons"]["G_vs_A_score_rmse_macro"], -1, criteria)
                    or _sig(q3["comparisons"]["G_vs_A_cross_pearson_macro"], 1, criteria))
        better_d1 = _sig(q3["comparisons"].get("G_vs_D1_cross_pearson_macro", {}), 1, criteria)
        q3.update({"improves_over_A": bool(better_a), "beats_D1": bool(better_d1),
                   "convergence": _convergence(rows, "G", "A", families, criteria),
                   "student_teacher_gap_rmse": _macro(aggregated_doc, "G", "score_gap_rmse", families),
                   "student_teacher_gap_nrmse": _macro(aggregated_doc, "G", "score_gap_nrmse", families)})
        if not better_a:
            q3["verdict"] = "not_supported"
        elif better_d1:
            q3["verdict"] = "supported_distillation"
        else:
            q3["verdict"] = "efficiency_or_fit_gain_only"

    # ---------------- Q4: Initialization (H) ----------------
    q4: Dict[str, Any] = {"comparisons": {}, "verdict": "not_supported"}
    if "H" in methods and "H_random" in methods:
        comparisons = {
            "H_vs_H_random_cross_pearson_macro": compare("H", "H_random", "cross_pearson", "macro"),
            "H_vs_H_random_score_rmse_macro": compare("H", "H_random", "score_rmse", "macro"),
            "H_vs_H_random_cross_nrmse_macro": compare("H", "H_random", "cross_nrmse", "macro"),
            "H_vs_H_random_crps_macro": compare("H", "H_random", "crps", "macro"),
        }
        if "mixture" in families:
            comparisons["H_vs_H_random_cross_pearson_mixture"] = compare(
                "H", "H_random", "cross_pearson", "mixture")
        q4["comparisons"] = _holm_block(comparisons)
        final_gain = _sig(q4["comparisons"]["H_vs_H_random_cross_pearson_macro"], 1, criteria)
        convergence = _convergence(rows, "H", "H_random", families, criteria)
        q4.update({"final_gain": bool(final_gain), "convergence": convergence,
                   "init_only_val_dsm": _macro(aggregated_doc, "H_init_only", "initial_val_dsm", families)})
        if final_gain:
            q4["verdict"] = "supported_initialization"
        elif convergence.get("faster", False):
            q4["verdict"] = "training_efficiency_only"

    # ---------------- Q5: hybrid vs D1 (multiplicity-controlled) ----------------
    # Pre-registered: test EVERY hybrid against D1 (macro cross-Pearson primary), Holm across
    # the hybrid family, require n>=min_n and CI>0. The "best hybrid" label is diagnostic only;
    # it cannot be used for a second, unadjusted test (no Test-based cherry-picking).
    q5: Dict[str, Any] = {"comparisons": {}, "verdict": "not_supported"}
    if hybrid_methods and "D1" in methods:
        comparisons = {}
        for method in hybrid_methods:
            comparisons[f"{method}_vs_D1_cross_pearson_macro"] = compare(
                method, "D1", "cross_pearson", "macro")
            comparisons[f"{method}_vs_D1_cross_nrmse_macro"] = compare(
                method, "D1", "cross_nrmse", "macro")
            if "mixture" in families:
                comparisons[f"{method}_vs_D1_cross_pearson_mixture"] = compare(
                    method, "D1", "cross_pearson", "mixture")
        q5["comparisons"] = _holm_block(comparisons)
        winners = []
        for method in hybrid_methods:
            key = f"{method}_vs_D1_cross_pearson_macro"
            significant = (_sig(q5["comparisons"].get(key, {}), 1, criteria)
                           and q5["comparisons"][key]["mean_diff"] > float(criteria["q5_min_effect"]))
            if significant:
                winners.append(method)
        q5.update({"best_hybrid": best_overall, "hybrids_tested": hybrid_methods,
                   "winners_vs_D1": winners,
                   "diagnostic_best_hybrid_by_test_macro": best_overall})
        q5["verdict"] = "hybrid_exceeds_MDN" if winners else "MDN_remains_best"

    # ---------------- Q6: attribution ----------------
    q6: Dict[str, Any] = {"comparisons": {}, "efficiency": {}, "anchors": {}}
    pairs = (("E", "A0"), ("A2", "E"), ("F", "A"), ("B2", "F"), ("B3", "F"),
             ("G", "A"), ("G_beta_10", "G"), ("G_beta_0.1", "G"),
             ("H", "H_random"), ("H_frozen", "H"), ("A_wide", "A"))
    comparisons = {}
    for a, b in pairs:
        if a in methods and b in methods:
            comparisons[f"{a}_vs_{b}_cross_pearson_macro"] = compare(a, b, "cross_pearson", "macro")
            if "mixture" in families:
                comparisons[f"{a}_vs_{b}_cross_pearson_mixture"] = compare(a, b, "cross_pearson", "mixture")
    q6["comparisons"] = _holm_block(comparisons)
    for method in methods:
        q6["efficiency"][method] = {
            key: _macro(aggregated_doc, method, key, families)
            for key in ("params_total", "params_trainable", "flops_per_sample_estimate",
                        "train_time_sec", "teacher_train_time_sec", "total_train_time_sec",
                        "infer_ms_per_sample", "checkpoint_mb")
        }
        q6["efficiency"][method]["params_ratio_vs_A"] = (
            _macro(aggregated_doc, method, "params_total", families)
            / _macro(aggregated_doc, "A", "params_total", families)
            if math.isfinite(_macro(aggregated_doc, "A", "params_total", families)) else float("nan"))
        q6["efficiency"][method]["flops_ratio_vs_A"] = (
            _macro(aggregated_doc, method, "flops_per_sample_estimate", families)
            / _macro(aggregated_doc, "A", "flops_per_sample_estimate", families)
            if math.isfinite(_macro(aggregated_doc, "A", "flops_per_sample_estimate", families)) else float("nan"))
    q6["anchors"] = {
        "E_anchor_nll": _macro(aggregated_doc, "E", "anchor_nll", families) if "E" in methods else float("nan"),
        "A2_anchor_nll": _macro(aggregated_doc, "A2", "anchor_nll", families) if "A2" in methods else float("nan"),
        "D0_nll": _macro(aggregated_doc, "D0", "nll", families) if "D0" in methods else float("nan"),
        "D1_nll": _macro(aggregated_doc, "D1", "nll", families) if "D1" in methods else float("nan"),
    }

    situations = _situation_labels(q1, q2, q3, q4, q5)
    analysis = {
        "ranking": ranking,
        "best_hybrid": best,
        "criteria": criteria,
        "q1_anchor": q1, "q2_features": q2, "q3_distillation": q3,
        "q4_initialization": q4, "q5_vs_MDN": q5, "q6_attribution": q6,
        "situations": situations,
        "failures": failures,
        "regions": aggregated_doc.get("regions", {}),
        "methods_available": methods,
        "matrix_completion": {
            "expected_runs": expected_runs,
            "completed_runs": completed_runs,
            "complete": bool(matrix_complete),
            "allow_partial": bool(allow_partial),
        },
    }
    if write:
        write_json(result_root / "analysis.json", analysis)
        _write_markdown(result_root / "analysis_tables.md", analysis, aggregated_doc, families)
    return analysis


def _situation_labels(q1: Mapping[str, Any], q2: Mapping[str, Any], q3: Mapping[str, Any],
                      q4: Mapping[str, Any], q5: Mapping[str, Any]) -> List[str]:
    labels: List[str] = []
    if q5.get("verdict") == "MDN_remains_best":
        labels.append("E: no fusion method exceeds the Jacobian-aware MDN")
    if q1.get("verdict") == "supported_anchor":
        labels.append("A: MDN analytical sensitivity is an effective diffusion score anchor")
    if q2.get("verdict") == "supported_features":
        labels.append("B: MDN distribution features help conditional sensitivity, beyond capacity")
    if q3.get("verdict") == "supported_distillation":
        labels.append("C: score distillation improves the student beyond DSM and beyond D1")
    if q3.get("verdict") == "efficiency_or_fit_gain_only":
        labels.append("C': distillation gives efficiency/fit gains only (not sensitivity innovation)")
    if q4.get("verdict") == "supported_initialization":
        labels.append("D: MDN initialization improves final diffusion performance")
    if q4.get("verdict") == "training_efficiency_only":
        labels.append("D': MDN initialization improves training efficiency only")
    if q1.get("verdict") == "improves_diffusion_only":
        labels.append("F: improves over standard diffusion but not proven to beat MDN")
    if not labels:
        labels.append("no pre-registered situation label triggered; report raw metrics")
    return labels


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=_default), encoding="utf-8")


def _default(value: Any) -> Any:
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(type(value))


def _write_markdown(path: Path, analysis: Mapping[str, Any],
                    aggregated: Mapping[str, Any], families: Sequence[str]) -> None:
    lines: List[str] = ["# M3.5 analysis tables (auto-generated)", ""]
    lines.append("## Ranking (macro over families)")
    for metric, entries in analysis["ranking"].items():
        if not entries:
            continue
        lines.append(f"\n### {metric}\n")
        lines.append("| method | value |\n|---|---:|")
        for method, value in entries:
            lines.append(f"| {method} | {value:.4f} |")
    lines.append("\n## Family-level cross-Pearson / cross-NRMSE / CRPS (mean±sd)")
    lines.append("| method | " + " | ".join(
        f"{family} crossP | {family} NRMSE | {family} CRPS" for family in families) + " |")
    lines.append("|---|" + "---:|" * (3 * len(families)))
    for method in analysis["methods_available"]:
        cells = []
        for family in families:
            for metric in ("cross_pearson", "cross_nrmse", "crps"):
                entry = aggregated["per_family"].get(method, {}).get(family, {}).get(metric, {})
                if entry and math.isfinite(entry.get("mean", float("nan"))):
                    cells.append(f"{entry['mean']:.4f}±{entry['sd']:.4f}")
                else:
                    cells.append("—")
        lines.append(f"| {method} | " + " | ".join(cells) + " |")
    for qname, key in (("Q1 anchor (E)", "q1_anchor"), ("Q2 features (F)", "q2_features"),
                       ("Q3 distillation (G)", "q3_distillation"),
                       ("Q4 initialization (H)", "q4_initialization"),
                       ("Q5 best hybrid vs D1", "q5_vs_MDN"),
                       ("Q6 attribution", "q6_attribution")):
        block = analysis[key]
        lines.append(f"\n## {qname}")
        if "verdict" in block:
            lines.append(f"\nverdict: **{block.get('verdict')}**\n")
        lines.append(_format_comparisons(block.get("comparisons", {})))
        extra = {k: v for k, v in block.items() if k not in ("comparisons", "verdict", "criteria")}
        if extra:
            lines.append("\n```json\n" + json.dumps(extra, indent=2, ensure_ascii=False, default=_default) + "\n```")
    lines.append("\n## Situations")
    lines.extend([f"- {label}" for label in analysis.get("situations", [])])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _format_comparisons(comparisons: Mapping[str, Mapping[str, Any]]) -> str:
    lines = ["| comparison | mean diff | 95% CI | p | p_holm | n | dz |", "|---|---:|---|---:|---:|---:|---:|"]
    for name, values in comparisons.items():
        if not math.isfinite(values.get("mean_diff", float("nan"))):
            continue
        lines.append(
            f"| {name} | {values['mean_diff']:+.4f} | "
            f"[{values['ci_low']:+.4f}, {values['ci_high']:+.4f}] | "
            f"{values.get('p_value', float('nan')):.4f} | "
            f"{values.get('p_holm', float('nan')):.4f} | {values.get('n', 0)} | "
            f"{values.get('cohen_dz', float('nan')):+.3f} |"
        )
    return "\n".join(lines)
