"""M1 experiment: MDN teacher vs oracle (conditional density / noised score / Jacobian).

For every (DGP family, seed):
1. fit the MDN teacher on Train (checkpoint selection on Val);
2. evaluate on **Val**: conditional NLL vs oracle NLL, noised-score RMSE,
   score-Jacobian cross-Pearson / NRMSE / energy ratio across noise levels,
   dependency AUROC as a secondary observation;
3. save checkpoint + per-run metrics; aggregate across seeds.

Test is not read in M1 (protocol §5). See reports/M1_report.md.
"""

from __future__ import annotations

import csv
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np
import torch

from ..config import deep_merge
from ..data import DGPParams, Oracle, SyntheticDGP, build_splits
from ..evaluation import (
    TeacherProvider,
    compute_informative_levels,
    evaluate_jacobians,
    evaluate_teacher_density,
    mean_std,
)
from ..log_utils import get_logger
from ..models.schedule import VPSchedule
from ..reproducibility import RunContext, resolve_device, resolve_dtype, seed_everything, write_json
from ..trainers.teacher import TeacherTrainer

RUN_METRIC_KEYS = (
    "nll_teacher", "nll_gap", "cross_pearson", "cross_nrmse", "cross_energy",
    "full_pearson", "score_rmse", "score_pearson", "detection_auroc",
)


def _flatten_run(family: str, seed: int, metrics: Mapping[str, Any]) -> Dict[str, Any]:
    jac = metrics["jacobian"]
    density = metrics["density"]
    overall = jac["overall"]
    row: Dict[str, Any] = {
        "family": family,
        "seed": int(seed),
        "best_step": metrics["train"]["best_step"],
        "val_total": metrics["train"]["best_val"],
        "nll_teacher": density["nll_teacher"],
        "nll_oracle": density["nll_oracle"],
        "nll_gap": density["nll_gap"],
        "cross_pearson": overall["cross_pearson"],
        "cross_nrmse": overall["cross_nrmse"],
        "cross_energy": overall["cross_energy"],
        "full_pearson": overall["full_pearson"],
        "full_nrmse": overall["full_nrmse"],
        "score_rmse": overall["score_rmse"],
        "score_pearson": overall["score_pearson"],
        "detection_auroc": jac["detection"]["auroc"],
        "detection_auprc": jac["detection"]["auprc"],
        "n_informative": len(jac["informative_levels"]),
        "elapsed_sec": metrics.get("elapsed_sec", float("nan")),
    }
    for band, values in jac["per_band"].items():
        row[f"cross_pearson_{band}"] = values["cross_pearson"]
        row[f"cross_nrmse_{band}"] = values["cross_nrmse"]
    return row


def aggregate(runs: Mapping[str, Mapping[str, Any]]) -> Dict[str, Any]:
    rows = [_flatten_run(metrics["family"], metrics["seed"], metrics) for metrics in runs.values()]
    metric_keys = [k for k in rows[0] if k not in ("family", "seed")]
    families = sorted({str(row["family"]) for row in rows})
    summary: Dict[str, Any] = {"rows": rows, "families": {}, "overall": {}}
    for family in families:
        family_rows = [row for row in rows if row["family"] == family]
        summary["families"][family] = {
            key: {"mean": mean_std([row[key] for row in family_rows])[0],
                  "std": mean_std([row[key] for row in family_rows])[1]}
            for key in metric_keys
        }
    summary["overall"] = {
        key: {"mean": mean_std([row[key] for row in rows])[0],
              "std": mean_std([row[key] for row in rows])[1]}
        for key in metric_keys
    }
    return summary


def write_csv(path: Path, summary: Mapping[str, Any]) -> None:
    rows = summary["rows"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def run(
    cfg: Mapping[str, Any],
    families: Optional[Sequence[str]] = None,
    seeds: Optional[Sequence[int]] = None,
    device_name: Optional[str] = None,
    logger=None,
) -> Dict[str, Any]:
    logger = logger or get_logger()
    families = list(families or cfg["data"]["families"])
    seeds = list(seeds or cfg["run"]["seeds"])
    device = resolve_device(device_name or cfg["run"]["device"])
    dtype = resolve_dtype(cfg["run"]["dtype"])
    schedule = VPSchedule.from_config(cfg)
    reports_dir = Path(cfg["run"]["reports_dir"])
    out_dir = reports_dir / "results" / "m1"
    out_dir.mkdir(parents=True, exist_ok=True)
    repo_root = Path(cfg["run"]["repo_root"]).resolve()
    logger.info("M1 teacher: device=%s dtype=%s families=%s seeds=%s", device, dtype, families, seeds)

    runs: Dict[str, Dict[str, Any]] = {}
    for family in families:
        for seed in seeds:
            t0 = time.time()
            family_cfg = deep_merge(cfg, {"data": {"family": family}})
            seed_everything(seed)
            dgp = SyntheticDGP(DGPParams.from_config(family_cfg["data"]))
            splits = build_splits(dgp, family_cfg["data"], seed=seed)
            oracle = Oracle(dgp, splits.standardizer, dtype=dtype, device=device)
            with RunContext.create(
                family_cfg, seed, cfg["run"]["artifacts_dir"], repo_root=repo_root, tag=f"m1_{family}"
            ) as ctx:
                trainer = TeacherTrainer(family_cfg, splits, seed, device, dtype, logger=logger)
                result = trainer.fit()
                ctx.save_checkpoint(
                    {
                        "phase": "m1_teacher",
                        "family": family,
                        "model_state": result.state_dict,
                        "best_val": result.best_val,
                        "best_step": result.best_step,
                    },
                    filename="teacher.pt",
                )
                mask_info = compute_informative_levels(oracle, splits, schedule, family_cfg)
                provider = TeacherProvider(result.model)
                jac_metrics = evaluate_jacobians(
                    provider, oracle, splits, schedule, family_cfg, "val",
                    informative_mask=mask_info["mask"], provider_device=device, provider_dtype=dtype,
                )
                density = evaluate_teacher_density(
                    result.model, oracle, splits, family_cfg, "val", device, dtype
                )
                metrics = {
                    "phase": "m1_teacher",
                    "family": family,
                    "seed": int(seed),
                    "config_hash": ctx.manifest["config_hash"],
                    "git": ctx.manifest["git"],
                    "device": str(device),
                    "train": {
                        "best_val": result.best_val,
                        "best_step": result.best_step,
                        "history": result.history,
                    },
                    "informative": mask_info,
                    "density": density,
                    "jacobian": jac_metrics,
                    "elapsed_sec": round(time.time() - t0, 1),
                }
                ctx.write_metrics("m1_teacher", metrics)
                write_json(out_dir / f"{family}_s{seed}.json", metrics)
                runs[f"{family}_s{seed}"] = metrics
                overall = jac_metrics["overall"]
                logger.info(
                    "[m1 %s s%d] step=%d valNLL=%.4f (gap %+.4f) crossP=%.4f NRMSE=%.4f E=%.3f AUROC=%.3f %.1fs",
                    family, seed, result.best_step, density["nll_teacher"], density["nll_gap"],
                    overall["cross_pearson"], overall["cross_nrmse"], overall["cross_energy"],
                    jac_metrics["detection"]["auroc"], time.time() - t0,
                )

    summary = aggregate(runs)
    write_json(reports_dir / "results" / "m1_teacher_summary.json", summary)
    write_csv(reports_dir / "results" / "m1_teacher_summary.csv", summary)
    logger.info("M1 done: %d runs; summary -> reports/results/m1_teacher_summary.{json,csv}", len(runs))
    return {"runs": runs, "summary": summary}
