"""M2 experiment: standard VP conditional diffusion (epsilon prediction / DSM / score conversion).

For every (DGP family, seed):
1. train the standard diffusion (DSM only) on Train, select checkpoint on Val;
2. evaluate on **Val**: DSM validation loss, noised-score RMSE/Pearson vs oracle,
   score-Jacobian cross-Pearson / NRMSE / energy ratio across informative noise levels
   (the Jacobian diagnostic is reported here as a baseline for M3; it is not trained);
3. save checkpoint + per-run metrics; aggregate across seeds.

Test is not read in M2 (protocol §5).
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
    DiffusionProvider,
    compute_informative_levels,
    evaluate_jacobians,
    mean_std,
)
from ..log_utils import get_logger
from ..models.schedule import VPSchedule
from ..reproducibility import RunContext, resolve_device, resolve_dtype, seed_everything, write_json
from ..trainers.diffusion import DiffusionTrainer


def _flatten_run(family: str, seed: int, metrics: Mapping[str, Any]) -> Dict[str, Any]:
    jac = metrics["jacobian"]
    overall = jac["overall"]
    row: Dict[str, Any] = {
        "family": family,
        "seed": int(seed),
        "best_step": metrics["train"]["best_step"],
        "val_total": metrics["train"]["best_val"],
        "val_dsm": metrics["train"]["val_dsm"],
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
    out_dir = reports_dir / "results" / "m2"
    out_dir.mkdir(parents=True, exist_ok=True)
    repo_root = Path(cfg["run"]["repo_root"]).resolve()
    logger.info("M2 diffusion: device=%s dtype=%s families=%s seeds=%s", device, dtype, families, seeds)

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
                family_cfg, seed, cfg["run"]["artifacts_dir"], repo_root=repo_root, tag=f"m2_{family}"
            ) as ctx:
                trainer = DiffusionTrainer(family_cfg, splits, seed, device, dtype, logger=logger)
                result = trainer.fit()
                ctx.save_checkpoint(
                    {
                        "phase": "m2_diffusion",
                        "family": family,
                        "model_state": result.state_dict,
                        "best_val": result.best_val,
                        "best_step": result.best_step,
                    },
                    filename="diffusion.pt",
                )
                mask_info = compute_informative_levels(oracle, splits, schedule, family_cfg)
                provider = DiffusionProvider(result.model)
                jac_metrics = evaluate_jacobians(
                    provider, oracle, splits, schedule, family_cfg, "val",
                    informative_mask=mask_info["mask"], provider_device=device, provider_dtype=dtype,
                )
                val_dsm = float(result.history[-1]["val_dsm"]) if result.history else float("nan")
                metrics = {
                    "phase": "m2_diffusion",
                    "family": family,
                    "seed": int(seed),
                    "config_hash": ctx.manifest["config_hash"],
                    "git": ctx.manifest["git"],
                    "device": str(device),
                    "train": {
                        "best_val": result.best_val,
                        "best_step": result.best_step,
                        "val_dsm": val_dsm,
                        "history": result.history,
                        "grad_diagnostics": result.grad_diagnostics,
                    },
                    "informative": mask_info,
                    "jacobian": jac_metrics,
                    "elapsed_sec": round(time.time() - t0, 1),
                }
                ctx.write_metrics("m2_diffusion", metrics)
                write_json(out_dir / f"{family}_s{seed}.json", metrics)
                runs[f"{family}_s{seed}"] = metrics
                overall = jac_metrics["overall"]
                logger.info(
                    "[m2 %s s%d] step=%d valDSM=%.4f scoreRMSE=%.4f crossP=%.4f NRMSE=%.4f AUROC=%.3f %.1fs",
                    family, seed, result.best_step, val_dsm, overall["score_rmse"],
                    overall["cross_pearson"], overall["cross_nrmse"],
                    jac_metrics["detection"]["auroc"], time.time() - t0,
                )

    summary = aggregate(runs)
    write_json(reports_dir / "results" / "m2_diffusion_summary.json", summary)
    write_csv(reports_dir / "results" / "m2_diffusion_summary.csv", summary)
    logger.info("M2 done: %d runs; summary -> reports/results/m2_diffusion_summary.{json,csv}", len(runs))
    return {"runs": runs, "summary": summary}
