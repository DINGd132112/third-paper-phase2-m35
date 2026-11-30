# coding: utf-8
"""Generate markdown tables for the M3.5 reports from aggregated/analysis JSON.

Usage: python scripts/m35_report_tables.py
Writes reports/results/m35/report_tables.md (deterministic; no model training/eval).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sadiff.config import load_config  # noqa: E402

MAIN_ORDER = ["A", "B", "C", "D0", "D1", "E", "F", "G", "H"]
ABLATION_ORDER = ["A0", "A2", "A_wide", "B2", "B3", "G_beta_0.1", "G_beta_10",
                  "H_random", "H_init_only", "H_frozen"]
FAMILIES = ["gaussian", "mixture", "student_t"]


def _fmt(entry: Mapping[str, Any], digits: int = 4) -> str:
    if not entry:
        return "—"
    mean = entry.get("mean")
    sd = entry.get("sd")
    if mean is None or not isinstance(mean, (int, float)) or mean != mean:
        return "—"
    if sd is None or not isinstance(sd, (int, float)) or sd != sd:
        return f"{mean:.{digits}f}"
    return f"{mean:.{digits}f}±{sd:.{digits}f}"


def _table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---:|" * len(header)]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "m35.yaml"))
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args(argv)
    os.chdir(ROOT)
    cfg = load_config(Path(args.config))
    result_root = Path(str(cfg["run"]["reports_dir"])) / "results" / "m35"
    aggregated = json.loads((result_root / "aggregated.json").read_text(encoding="utf-8"))
    analysis_path = result_root / "analysis.json"
    analysis = json.loads(analysis_path.read_text(encoding="utf-8")) if analysis_path.exists() else {}
    lines: List[str] = ["# M3.5 report tables (auto-generated)", ""]

    lines.append("## 1. Main matrix: per-family Test metrics (mean±SD over 10 seeds)")
    for family in FAMILIES:
        lines.append(f"\n### {family}\n")
        header = ["method", "cross-Pearson↑", "cross-NRMSE↓", "energy", "score RMSE↓",
                  "Score Pearson↑", "dependency AUROC↑", "CRPS↓(PF-sampled)", "CRPS closed", "PICP90"]
        rows = []
        for method in MAIN_ORDER:
            fam = aggregated["per_family"].get(method, {}).get(family, {})
            rows.append([
                method,
                _fmt(fam.get("cross_pearson", {})),
                _fmt(fam.get("cross_nrmse", {})),
                _fmt(fam.get("cross_energy", {})),
                _fmt(fam.get("score_rmse", {})),
                _fmt(fam.get("score_pearson", {})),
                _fmt(fam.get("detection_auroc", {})),
                _fmt(fam.get("crps", {})),
                _fmt(fam.get("crps_closed", {})),
                _fmt(fam.get("picp90", {}), 3),
            ])
        lines.append(_table(header, rows))

    lines.append("\n## 2. Macro over three families")
    header = ["method", "cross-Pearson", "cross-NRMSE", "score RMSE", "CRPS", "PICP90",
              "AUROC", "params", "FLOPs/sample", "train s", "teacher s", "total train s",
              "params ratio A", "FLOPs ratio A"]
    rows = []
    for method in MAIN_ORDER:
        macro = aggregated["macro"].get(method, {})
        rows.append([
            method,
            _fmt(macro.get("cross_pearson", {})),
            _fmt(macro.get("cross_nrmse", {})),
            _fmt(macro.get("score_rmse", {})),
            _fmt(macro.get("crps", {})),
            _fmt(macro.get("picp90", {}), 3),
            _fmt(macro.get("detection_auroc", {}), 3),
            _fmt(macro.get("params_total", {}), 0),
            _fmt(macro.get("flops_per_sample_estimate", {}), 0),
            _fmt(macro.get("train_time_sec", {}), 1),
            _fmt(macro.get("teacher_train_time_sec", {}), 1),
            _fmt(macro.get("total_train_time_sec", {}), 1),
            _fmt(macro.get("params_ratio_vs_A", {}), 2),
            _fmt(macro.get("flops_ratio_vs_A", {}), 2),
        ])
    lines.append(_table(header, rows))

    lines.append("\n## 3. Paired comparisons (macro, 10 paired seeds): mean diff [95% CI], p_holm, n")
    rows = []
    if analysis:
        qmap = [("Q1", analysis.get("q1_anchor", {})), ("Q2", analysis.get("q2_features", {})),
                ("Q3", analysis.get("q3_distillation", {})),
                ("Q4", analysis.get("q4_initialization", {})),
                ("Q5", analysis.get("q5_vs_MDN", {})),
                ("Q6", analysis.get("q6_attribution", {}))]
        for label, block in qmap:
            for name, values in block.get("comparisons", {}).items():
                if not values or values.get("mean_diff") != values.get("mean_diff"):
                    continue
                rows.append([
                    label, name,
                    f"{values['mean_diff']:+.4f}",
                    f"[{values['ci_low']:+.4f}, {values['ci_high']:+.4f}]",
                    f"{values.get('p_holm', float('nan')):.4f}",
                    f"{values.get('p_value', float('nan')):.4f}",
                    str(values.get("n", 0)),
                    f"{values.get('cohen_dz', float('nan')):+.2f}",
                ])
    lines.append(_table(["block", "comparison", "mean diff", "95% CI", "p_holm", "p_raw", "n", "dz"], rows))

    lines.append("\n## 4. Ablations / controls (macro, mean±SD)")
    header = ["method", "cross-Pearson", "cross-NRMSE", "score RMSE", "CRPS", "PICP90",
              "params trainable", "train s", "teacher s"]
    rows = []
    for method in ABLATION_ORDER:
        macro = aggregated["macro"].get(method, {})
        rows.append([
            method,
            _fmt(macro.get("cross_pearson", {})),
            _fmt(macro.get("cross_nrmse", {})),
            _fmt(macro.get("score_rmse", {})),
            _fmt(macro.get("crps", {})),
            _fmt(macro.get("picp90", {}), 3),
            _fmt(macro.get("params_trainable", {}), 0),
            _fmt(macro.get("train_time_sec", {}), 1),
            _fmt(macro.get("teacher_train_time_sec", {}), 1),
        ])
    lines.append(_table(header, rows))

    lines.append("\n## 5. Mixture region analysis (mean±SD over seeds)")
    header = ["method", "peak score RMSE", "peak Jacobian r", "peak NRMSE",
              "interpeak score RMSE", "interpeak r", "interpeak NRMSE",
              "low-density score RMSE", "low-density r", "low-density NRMSE"]
    rows = []
    for method in MAIN_ORDER + ABLATION_ORDER:
        region = aggregated.get("regions", {}).get(method)
        if not region:
            continue
        rows.append([method] + [_fmt(region.get(f"{name}_{metric}", {}))
                                for name in ("peak", "interpeak", "low_density")
                                for metric in ("score_rmse", "jac_pearson", "jac_nrmse")])
    lines.append(_table(header, rows))

    lines.append("\n## 6. Auxiliary diagnostics")
    lines.append("\n### Pretrained-encoder transfer (H) / parameter matching (A_wide)")
    rows = []
    for method in ("H", "H_random", "H_frozen", "H_init_only", "A_wide"):
        macro = aggregated["macro"].get(method, {})
        rows.append([method,
                     _fmt(macro.get("transferred_params", {}), 0),
                     _fmt(macro.get("transfer_ratio", {}), 3),
                     _fmt(macro.get("matched_target_trainable", {}), 0),
                     _fmt(macro.get("matched_trainable", {}), 0),
                     _fmt(macro.get("attention_width", {}), 0),
                     _fmt(macro.get("initial_val_dsm", {}), 4)])
    lines.append(_table(["method", "transferred params", "transfer ratio", "target trainable",
                         "matched trainable", "width", "initial val DSM"], rows))
    lines.append("\n### Distillation student-teacher gap (G / G_beta)")
    rows = []
    for method in ("G", "G_beta_0.1", "G_beta_10"):
        macro = aggregated["macro"].get(method, {})
        rows.append([method, _fmt(macro.get("score_gap_rmse", {})),
                     _fmt(macro.get("score_gap_nrmse", {})), _fmt(macro.get("beta", {}), 2)])
    lines.append(_table(["method", "score gap RMSE", "score gap NRMSE", "beta"], rows))

    if analysis:
        lines.append("\n## 7. Pre-registered verdicts")
        for key in ("q1_anchor", "q2_features", "q3_distillation", "q4_initialization", "q5_vs_MDN"):
            lines.append(f"- {key}: **{analysis[key].get('verdict')}**")
        lines.append("\nSituations:")
        lines.extend([f"- {item}" for item in analysis.get("situations", [])])
        completion = analysis.get("matrix_completion", {})
        lines.append(f"\nMatrix completion: {completion.get('completed_runs')}/"
                     f"{completion.get('expected_runs')} (complete={completion.get('complete')})")

    output = result_root / "report_tables.md"
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {output} ({len(lines)} lines)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
