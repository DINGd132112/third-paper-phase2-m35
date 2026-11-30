"""M3.5 analysis: pre-registered Q1-Q6 verdicts, situation labels, efficiency and failures.

Consumes ``aggregated.json`` + run rows and writes ``analysis.json`` plus
``analysis_tables.md`` (numbers cited by the M3.5 reports). Verdict thresholds follow
``docs/M35_PROTOCOL_ADDENDUM.md`` §9; no Test-based interpretation changes.
"""

from __future__ import annotations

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
    _holm,
    _mean_sd,
    _signflip_pvalue,
)
from .m35_configs import ALL_METHODS, get_method

METRIC_DIRECTION = {
    "cross_pearson": 1, "cross_nrmse": -1, "cross_energy": 0,
    "full_pearson": 1, "score_rmse": -1, "score_pearson": 1,
    "detection_auroc": 1, "crps": -1, "picp90": 0, "nll": -1,
    "cross_pearson_high": 1, "cross_pearson_low": 1, "cross_pearson_mid": 1,
}


def _load(path: Path) -> Optional[Any]:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _rows_by(rows: Sequence[Mapping[str, Any]], method: str, family: str) -> List[Mapping[str, Any]]:
    return [row for row in rows if row["method"] == method and row["family"] == family
            and row["status"] == "completed"]


def _paired_diffs(rows: Sequence[Mapping[str, Any]], a: str, b: str, metric: str,
                  family: str) -> np.ndarray:
    out = []
    seeds = sorted({int(row["seed"]) for row in rows})
    for seed in seeds:
        va = [row.get(metric) for row in rows
              if row["method"] == a and row["family"] == family and int(row["seed"]) == seed
              and row["status"] == "completed"]
        vb = [row.get(metric) for row in rows
              if row["method"] == b and row["family"] == family and int(row["seed"]) == seed
              and row["status"] == "completed"]
        if va and vb and va[0] is not None and vb[0] is not None:
            value = float(va[0]) - float(vb[0])
            if math.isfinite(value):
                out.append(value)
    return np.asarray(out, dtype=np.float64)


def _compare(rows: Sequence[Mapping[str, Any]], a: str, b: str, metric: str, family: str,
             bootstrap: int = 10000, ci: float = 0.95) -> Dict[str, Any]:
    diffs = _paired_diffs(rows, a, b, metric, family)
    if diffs.size == 0:
        return {"mean_diff": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"),
                "p_value": float("nan"), "n": 0, "cohen_dz": float("nan")}
    rng = np.random.default_rng(hash((a, b, metric, family)) % (2 ** 32))
    lo, hi = _bootstrap_ci(diffs, bootstrap, ci, rng)
    sd = float(diffs.std(ddof=1)) if diffs.size > 1 else float("nan")
    return {"mean_diff": float(diffs.mean()), "ci_low": lo, "ci_high": hi,
            "p_value": _signflip_pvalue(diffs), "n": int(diffs.size),
            "cohen_dz": float(diffs.mean() / sd) if math.isfinite(sd) and sd > 0 else float("nan")}


def _significant(result: Mapping[str, Any], direction: int) -> bool:
    """Two-sided CI/p significant and effect in the pre-registered direction."""
    if not math.isfinite(result.get("p_value", float("nan"))):
        return False
    if result["p_value"] >= 0.05:
        return False
    if direction > 0:
        return result["ci_low"] > 0.0
    if direction < 0:
        return result["ci_high"] < 0.0
    return result["ci_low"] > 0.0 or result["ci_high"] < 0.0


def _macro_metric(aggregated: Mapping[str, Any], method: str, metric: str) -> Dict[str, float]:
    macro = aggregated["macro"].get(method, {})
    if metric in macro:
        return macro[metric]
    per_family = aggregated["per_family"].get(method, {})
    values = [per_family[family][metric] for family in per_family if metric in per_family[family]]
    values = [v for v in values if math.isfinite(v["mean"])]
    if not values:
        return {"mean": float("nan"), "sd": float("nan"), "n": 0}
    return {"mean": float(np.mean([v["mean"] for v in values])),
            "sd": float(np.std([v["mean"] for v in values], ddof=1)) if len(values) > 1 else 0.0,
            "n": len(values)}


def analyze(cfg: Mapping[str, Any], write: bool = True) -> Dict[str, Any]:
    result_root = Path(str(cfg["run"]["reports_dir"])) / "results" / "m35"
    aggregated_doc = _load(result_root / "aggregated.json")
    if aggregated_doc is None:
        raise FileNotFoundError("aggregated.json missing; run reaggregate_m35.py first")
    paired_doc = _load(result_root / "paired_tests.json") or {}
    failures = _load(result_root / "failures.json") or []
    rows: List[Mapping[str, Any]] = aggregated_doc["rows"]
    families = list(aggregated_doc["families"])
    methods = list(aggregated_doc["methods"])
    bootstrap = int(cfg["m35"]["stats"].get("bootstrap", 10000))
    ci = float(cfg["m35"]["stats"].get("ci", 0.95))

    def compare(a: str, b: str, metric: str, family: str) -> Dict[str, Any]:
        return _compare(rows, a, b, metric, family, bootstrap, ci)

    # ----- best hybrid / ranking -------------------------------------------------
    direction = lambda metric: METRIC_DIRECTION.get(metric, 1)
    ranking = {}
    for metric in ("cross_pearson", "cross_nrmse", "crps", "score_rmse"):
        entries = []
        for method in methods:
            value = _macro_metric(aggregated_doc, method, metric)
            entries.append((method, value["mean"]))
        entries = [(m, v) for m, v in entries if math.isfinite(v)]
        entries.sort(key=lambda kv: kv[1], reverse=(direction(metric) > 0))
        ranking[metric] = entries
    hybrid_methods = [m for m in ("E", "F", "G", "H") if m in methods]

    def best_hybrid(metric: str, family: str = "macro") -> Optional[str]:
        candidates = []
        for method in hybrid_methods:
            if family == "macro":
                value = _macro_metric(aggregated_doc, method, metric)["mean"]
            else:
                value = aggregated_doc["per_family"][method][family][metric]["mean"]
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

    # ----- Q1: MDN Anchor (E) ----------------------------------------------------
    q1 = {"comparisons": {}, "verdict": "inconclusive"}
    if "E" in methods and "A" in methods:
        for metric in ("cross_pearson", "cross_nrmse", "crps", "score_rmse"):
            q1["comparisons"][f"E_vs_A_{metric}_macro"] = compare("E", "A", metric, "macro")
        if "mixture" in families:
            for metric in ("cross_pearson", "cross_nrmse", "crps"):
                q1["comparisons"][f"E_vs_A_{metric}_mixture"] = compare("E", "A", metric, "mixture")
        if "C" in methods:
            q1["comparisons"]["E_vs_C_cross_pearson_macro"] = compare("E", "C", "cross_pearson", "macro")
        beat_a = _significant(q1["comparisons"].get("E_vs_A_cross_pearson_macro", {}), 1)
        beat_c = _significant(q1["comparisons"].get("E_vs_C_cross_pearson_macro", {}), 1)
        mixture_ok = True
        if "mixture" in families:
            a_nrmse = _macro_metric(aggregated_doc, "A", "cross_nrmse")["mean"]
            e_mix = q1["comparisons"].get("E_vs_A_cross_nrmse_mixture", {})
            mixture_ok = math.isfinite(e_mix.get("mean_diff", float("nan"))) and e_mix["mean_diff"] < 0
        crps_diff = q1["comparisons"].get("E_vs_A_crps_macro", {})
        crps_ok = math.isfinite(crps_diff.get("mean_diff", float("nan"))) and crps_diff["mean_diff"] <= 0.0
        q1["beat_A"] = bool(beat_a)
        q1["beat_C"] = bool(beat_c)
        q1["mixture_improved"] = bool(mixture_ok)
        q1["crps_not_degraded"] = bool(crps_ok)
        if beat_a and beat_c and mixture_ok and crps_ok:
            q1["verdict"] = "supported_anchor"
        elif beat_a:
            q1["verdict"] = "improves_diffusion_only"

    # ----- Q2: MDN features (F) --------------------------------------------------
    q2 = {"comparisons": {}, "verdict": "inconclusive"}
    if "F" in methods and "A" in methods:
        q2["comparisons"]["F_vs_A_cross_pearson_macro"] = compare("F", "A", "cross_pearson", "macro")
        if "mixture" in families:
            q2["comparisons"]["F_vs_A_cross_pearson_mixture"] = compare("F", "A", "cross_pearson", "mixture")
        if "B3" in methods and "A" in methods:
            q2["comparisons"]["F_vs_B3_cross_pearson_macro"] = compare("F", "B3", "cross_pearson", "macro")
            q2["comparisons"]["B3_vs_A_cross_pearson_macro"] = compare("B3", "A", "cross_pearson", "macro")
        if "A_wide" in methods:
            q2["comparisons"]["A_wide_vs_A_cross_pearson_macro"] = compare("A_wide", "A", "cross_pearson", "macro")
            q2["comparisons"]["F_vs_A_wide_cross_pearson_macro"] = compare("F", "A_wide", "cross_pearson", "macro")
        beat_a = _significant(q2["comparisons"]["F_vs_A_cross_pearson_macro"], 1)
        mixture_ok = True
        if "mixture" in families:
            mixture_ok = _significant(q2["comparisons"].get("F_vs_A_cross_pearson_mixture", {}), 1)
        b3_degrades = False
        if "F_vs_B3_cross_pearson_macro" in q2["comparisons"]:
            b3_degrades = _significant(q2["comparisons"]["F_vs_B3_cross_pearson_macro"], 1)
        capacity_controlled = True
        if "A_wide_vs_A_cross_pearson_macro" in q2["comparisons"]:
            capacity_controlled = not _significant(q2["comparisons"]["A_wide_vs_A_cross_pearson_macro"], 1)
        q2.update({"beat_A": bool(beat_a), "mixture_improved": bool(mixture_ok),
                   "features_required": bool(b3_degrades), "capacity_controlled": bool(capacity_controlled)})
        if beat_a and mixture_ok and b3_degrades:
            q2["verdict"] = "supported_features"
        elif beat_a:
            q2["verdict"] = "improves_diffusion_only"

    # ----- Q3: Distillation (G) --------------------------------------------------
    q3 = {"comparisons": {}, "verdict": "inconclusive"}
    if "G" in methods and "A" in methods:
        for metric in ("cross_pearson", "score_rmse", "cross_nrmse", "crps"):
            q3["comparisons"][f"G_vs_A_{metric}_macro"] = compare("G", "A", metric, "macro")
        if "D1" in methods:
            for metric in ("cross_pearson", "cross_nrmse"):
                q3["comparisons"][f"G_vs_D1_{metric}_macro"] = compare("G", "D1", metric, "macro")
        g_better_than_a = _significant(q3["comparisons"]["G_vs_A_cross_pearson_macro"], 1)
        g_vs_d1 = q3["comparisons"].get("G_vs_D1_cross_pearson_macro", {})
        g_matches_d1 = not _significant(g_vs_d1, 1)
        g_worse_than_d1 = _significant(g_vs_d1, -1)
        conv = _convergence_speed(rows, "G", "A")
        q3.update({"improves_over_A": bool(g_better_than_a), "matches_D1": bool(g_matches_d1),
                   "worse_than_D1": bool(g_worse_than_d1), "convergence": conv})
        if g_better_than_a and g_worse_than_d1:
            q3["verdict"] = "efficiency_or_fit_gain_only"
        elif g_better_than_a:
            q3["verdict"] = "supported_distillation"

    # ----- Q4: Initialization (H) ------------------------------------------------
    q4 = {"comparisons": {}, "verdict": "inconclusive"}
    if "H" in methods and "H_random" in methods:
        for metric in ("cross_pearson", "score_rmse", "cross_nrmse", "crps"):
            q4["comparisons"][f"H_vs_H_random_{metric}_macro"] = compare("H", "H_random", metric, "macro")
        if "mixture" in families:
            q4["comparisons"]["H_vs_H_random_cross_pearson_mixture"] = compare(
                "H", "H_random", "cross_pearson", "mixture")
        final_gain = _significant(q4["comparisons"]["H_vs_H_random_cross_pearson_macro"], 1)
        conv = _convergence_speed(rows, "H", "H_random")
        q4.update({"final_gain": bool(final_gain), "convergence": conv,
                   "init_only_val_dsm": _init_only_val_dsm(rows, "H_init_only")})
        if final_gain:
            q4["verdict"] = "supported_initialization"
        elif conv.get("H_faster", False):
            q4["verdict"] = "training_efficiency_only"

    # ----- Q5: best hybrid vs D1 -----------------------------------------------
    q5 = {"comparisons": {}, "verdict": "inconclusive"}
    if best_overall and "D1" in methods:
        for family in families + ["macro"]:
            q5["comparisons"][f"{best_overall}_vs_D1_cross_pearson_{family}"] = compare(
                best_overall, "D1", "cross_pearson", family)
        beat_d1 = any(_significant(q5["comparisons"][f"{best_overall}_vs_D1_cross_pearson_{family}"], 1)
                      for family in families + ["macro"])
        q5.update({"best_hybrid": best_overall, "beats_D1": bool(beat_d1)})
        q5["verdict"] = "hybrid_exceeds_MDN" if beat_d1 else "MDN_remains_best"

    # ----- Q6: attribution -------------------------------------------------------
    q6 = {"comparisons": {}, "efficiency": {}}
    pairs = (("E", "A0"), ("A2", "E"), ("F", "A"), ("B2", "F"), ("B3", "F"),
             ("G", "A"), ("G_beta_10", "G"), ("G_beta_0.1", "G"),
             ("H", "H_random"), ("H_frozen", "H"), ("A_wide", "A"))
    for a, b in pairs:
        if a in methods and b in methods:
            q6["comparisons"][f"{a}_vs_{b}_cross_pearson_macro"] = compare(a, b, "cross_pearson", "macro")
            if "mixture" in families:
                q6["comparisons"][f"{a}_vs_{b}_cross_pearson_mixture"] = compare(a, b, "cross_pearson", "mixture")
    for method in methods:
        q6["efficiency"][method] = {
            key: _macro_metric(aggregated_doc, method, key)
            for key in ("params_total", "params_trainable", "flops_per_sample_estimate",
                        "train_time_sec", "infer_ms_per_sample", "checkpoint_mb")
        }
        family0 = families[0]
        base = aggregated_doc["per_family"].get(method, {}).get(family0, {}).get("params_total", {})
        reference = aggregated_doc["per_family"].get("A", {}).get(family0, {}).get("params_total", {})
        if math.isfinite(base.get("mean", float("nan"))) and math.isfinite(reference.get("mean", float("nan"))) \
                and reference["mean"] > 0:
            q6["efficiency"][method]["params_ratio_vs_A"] = float(base["mean"] / reference["mean"])

    situations = _situation_labels(q1, q2, q3, q4, q5)
    analysis = {
        "ranking": {metric: [(m, float(v)) for m, v in entries] for metric, entries in ranking.items()},
        "best_hybrid": best,
        "q1_anchor": q1, "q2_features": q2, "q3_distillation": q3,
        "q4_initialization": q4, "q5_vs_MDN": q5, "q6_attribution": q6,
        "situations": situations,
        "failures": failures,
        "regions": aggregated_doc.get("regions", {}),
    }
    if write:
        write_json(result_root / "analysis.json", analysis)
        _write_markdown(result_root / "analysis_tables.md", analysis)
    return analysis


def _convergence_speed(rows: Sequence[Mapping[str, Any]], method: str, reference: str) -> Dict[str, Any]:
    metric = "steps_to_90pct_val_dsm"
    diffs = _paired_diffs(rows, method, reference, metric, "gaussian")
    result: Dict[str, Any] = {"metric": metric, "n": int(diffs.size)}
    if diffs.size:
        result.update({"mean_diff": float(diffs.mean()),
                       "median_diff": float(np.median(diffs)),
                       "faster": bool(float(np.median(diffs)) < 0)})
    return result


def _init_only_val_dsm(rows: Sequence[Mapping[str, Any]], method: str) -> float:
    values = [row.get("initial_val_dsm") for row in rows if row["method"] == method]
    values = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    return float(np.mean(values)) if values else float("nan")


def _situation_labels(q1: Mapping[str, Any], q2: Mapping[str, Any], q3: Mapping[str, Any],
                      q4: Mapping[str, Any], q5: Mapping[str, Any]) -> List[str]:
    labels: List[str] = []
    if q5.get("verdict") == "MDN_remains_best":
        labels.append("E: no fusion method exceeds the Jacobian-aware MDN")
    if q1.get("verdict") == "supported_anchor":
        labels.append("A: MDN anchor improves diffusion")
    if q1.get("verdict") == "improves_diffusion_only":
        labels.append("F: improves diffusion but not proven to beat MDN")
    if q2.get("verdict") == "supported_features":
        labels.append("B: MDN features help conditional sensitivity")
    if q3.get("verdict") == "supported_distillation":
        labels.append("C: score distillation improves the student")
    if q3.get("verdict") == "efficiency_or_fit_gain_only":
        labels.append("C': distillation gives efficiency/fit gains only")
    if q4.get("verdict") == "supported_initialization":
        labels.append("D: MDN initialization improves final performance")
    if q4.get("verdict") == "training_efficiency_only":
        labels.append("D': initialization improves training efficiency only")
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


def _write_markdown(path: Path, analysis: Mapping[str, Any]) -> None:
    lines: List[str] = ["# M3.5 analysis tables (auto-generated)", ""]
    lines.append("## Ranking (macro over families)")
    for metric, entries in analysis["ranking"].items():
        lines.append(f"\n### {metric}\n")
        lines.append("| method | value |\n|---|---:|")
        for method, value in entries:
            lines.append(f"| {method} | {value:.4f} |")
    lines.append("\n## Q1 anchor (E)")
    lines.append(_format_comparisons(analysis["q1_anchor"].get("comparisons", {})))
    lines.append(f"\nverdict: **{analysis['q1_anchor'].get('verdict')}**")
    lines.append("\n## Q2 features (F)")
    lines.append(_format_comparisons(analysis["q2_features"].get("comparisons", {})))
    lines.append(f"\nverdict: **{analysis['q2_features'].get('verdict')}**")
    lines.append("\n## Q3 distillation (G)")
    lines.append(_format_comparisons(analysis["q3_distillation"].get("comparisons", {})))
    lines.append(f"\nverdict: **{analysis['q3_distillation'].get('verdict')}**")
    lines.append("\n## Q4 initialization (H)")
    lines.append(_format_comparisons(analysis["q4_initialization"].get("comparisons", {})))
    lines.append(f"\nverdict: **{analysis['q4_initialization'].get('verdict')}**")
    lines.append("\n## Q5 best hybrid vs D1")
    lines.append(_format_comparisons(analysis["q5_vs_MDN"].get("comparisons", {})))
    lines.append(f"\nverdict: **{analysis['q5_vs_MDN'].get('verdict')}**")
    lines.append("\n## Q6 attribution")
    lines.append(_format_comparisons(analysis["q6_attribution"].get("comparisons", {})))
    lines.append("\n## Situations")
    lines.extend([f"- {label}" for label in analysis.get("situations", [])])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _format_comparisons(comparisons: Mapping[str, Mapping[str, Any]]) -> str:
    lines = ["| comparison | mean diff | 95% CI | p | n | dz |", "|---|---:|---|---:|---:|---:|"]
    for name, values in comparisons.items():
        if not math.isfinite(values.get("mean_diff", float("nan"))):
            continue
        lines.append(
            f"| {name} | {values['mean_diff']:+.4f} | "
            f"[{values['ci_low']:+.4f}, {values['ci_high']:+.4f}] | "
            f"{values.get('p_value', float('nan')):.4f} | {values.get('n', 0)} | "
            f"{values.get('cohen_dz', float('nan')):+.3f} |"
        )
    return "\n".join(lines)
