"""M3 experiment: lambda_J pilot (Val-only), arms A-D, final Test evaluation, Q1-Q3.

Pipeline (docs/PROTOCOL.md §4-§6):
1. ``run_lambda_pilot``: on DGP=gaussian / seed=0, train Oracle-JA diffusion for each
   candidate lambda_J and pick the one minimising **Validation** cross-JRMSE subject
   to a <=5% Validation DSM degradation vs lambda_J=0. Test is never read.
2. ``run_arms``: for each (family, seed) fit a frozen data-driven teacher on Train,
   train arms A (DSM only), B (Oracle-JA), C (Teacher-JA), D (Jacobian-aware MDN),
   then evaluate **once** on Test with the frozen informative-level mask, and
   compute the pre-registered Q1-Q3 verdicts.
"""

from __future__ import annotations

import csv
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

from ..config import deep_merge
from ..data import DGPParams, Oracle, SyntheticDGP, build_splits
from ..evaluation import (
    DiffusionProvider,
    TeacherProvider,
    compute_informative_levels,
    evaluate_jacobians,
)
from ..evaluation.aggregate import macro_average, mean_std, pearson_gain_ratio, summarize_rows
from ..evaluation.metrics import band_index
from ..log_utils import get_logger
from ..models.schedule import VPSchedule
from ..reproducibility import RunContext, resolve_device, resolve_dtype, seed_everything, write_json
from ..targets import OracleJacobianTarget, TeacherJacobianTarget
from ..trainers import DiffusionTrainer, TeacherTrainer

METRIC_KEYS: Tuple[str, ...] = (
    "cross_pearson", "cross_nrmse", "cross_energy", "full_pearson", "score_rmse",
    "detection_auroc",
)
BAND_KEYS: Tuple[str, ...] = ("cross_pearson_low", "cross_pearson_mid", "cross_pearson_high")


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _build(cfg: Mapping[str, Any], family: str, seed: int, device: torch.device,
           dtype: torch.dtype) -> Tuple[Dict[str, Any], SyntheticDGP, Any, Oracle]:
    family_cfg = deep_merge(cfg, {"data": {"family": family}})
    seed_everything(seed)
    dgp = SyntheticDGP(DGPParams.from_config(family_cfg["data"]))
    splits = build_splits(dgp, family_cfg["data"], seed=seed)
    oracle = Oracle(dgp, splits.standardizer, dtype=dtype, device=device)
    return family_cfg, dgp, splits, oracle


def _evaluate(provider, oracle: Oracle, splits, schedule, cfg, split: str, mask: Sequence[int],
              device: torch.device, dtype: torch.dtype, allow_test: bool = False) -> Dict[str, Any]:
    return evaluate_jacobians(
        provider, oracle, splits, schedule, cfg, split,
        informative_mask=mask, provider_device=device, provider_dtype=dtype, allow_test=allow_test,
    )


def _band_metrics(jac: Mapping[str, Any]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for band, values in jac["per_band"].items():
        out[f"cross_pearson_{band}"] = float(values["cross_pearson"])
    return out


def _flatten_record(record: Mapping[str, Any]) -> Dict[str, Any]:
    row: Dict[str, Any] = {
        "family": record["family"],
        "seed": int(record["seed"]),
        "arm": record["arm"],
        "lambda_j": record.get("lambda_j", 0.0),
        "best_step": record["train"]["best_step"],
    }
    overall = record["jacobian"]["overall"]
    for key in METRIC_KEYS:
        row[key] = float(overall[key])
    row.update(_band_metrics(record["jacobian"]))
    return row


def _cells(record: Mapping[str, Any], bands: Mapping[str, Sequence[int]]) -> Dict[Tuple[int, str], float]:
    """Band-level cross-Pearson per target (informative levels only)."""
    informative = set(int(v) for v in record["jacobian"]["informative_levels"])
    grouped: Dict[Tuple[int, str], List[float]] = {}
    for row in record["jacobian"]["per_target_level"]:
        level = int(row["level"])
        if level not in informative:
            continue
        band = band_index(level, bands)
        grouped.setdefault((int(row["target"]), band), []).append(float(row["cross_pearson"]))
    return {key: float(np.mean(values)) for key, values in grouped.items()}


def _improvement_fraction(records_a: Sequence[Mapping[str, Any]],
                          records_b: Sequence[Mapping[str, Any]],
                          bands: Mapping[str, Sequence[int]]) -> float:
    """Fraction of (seed, target, band) cells where B's cross-Pearson exceeds A's."""
    cells_a: Dict[Tuple[int, int, str], float] = {}
    cells_b: Dict[Tuple[int, int, str], float] = {}
    for rec in records_a:
        for (target, band), value in _cells(rec, bands).items():
            cells_a[(int(rec["seed"]), target, band)] = value
    for rec in records_b:
        for (target, band), value in _cells(rec, bands).items():
            cells_b[(int(rec["seed"]), target, band)] = value
    keys = sorted(set(cells_a) & set(cells_b))
    if not keys:
        return float("nan")
    wins = [1.0 if cells_b[key] > cells_a[key] else 0.0 for key in keys]
    return float(np.mean(wins))


def _gain_ratio(records_a: Sequence[Mapping[str, Any]], records_b: Sequence[Mapping[str, Any]],
                records_c: Sequence[Mapping[str, Any]], families: Sequence[str]) -> Dict[str, float]:
    """Per-family and macro ``(C-A)/(B-A)`` on seed-mean overall cross-Pearson."""
    result: Dict[str, float] = {}
    ratios: List[float] = []
    for family in families:
        def _mean_pearson(records) -> float:
            values = [float(rec["jacobian"]["overall"]["cross_pearson"]) for rec in records
                      if rec["family"] == family]
            return float(np.mean(values)) if values else float("nan")

        ratio = pearson_gain_ratio(_mean_pearson(records_c), _mean_pearson(records_a), _mean_pearson(records_b))
        result[family] = ratio
        if np.isfinite(ratio):
            ratios.append(ratio)
    result["overall"] = float(np.mean(ratios)) if ratios else float("nan")
    return result


# ---------------------------------------------------------------------------
# verdicts (protocol §6.4)
# ---------------------------------------------------------------------------
def verdict_q1(metric: Mapping[str, float], criteria: Mapping[str, Any]) -> str:
    if (metric["cross_pearson"] >= float(criteria["cross_pearson_min"])
            and metric["cross_nrmse"] <= float(criteria["cross_nrmse_max"])):
        return "yes"
    if metric["cross_pearson"] >= float(criteria["partial_pearson_min"]):
        return "partial"
    return "no"


def verdict_q2(metric: Mapping[str, float], improve_fraction: float,
               criteria: Mapping[str, Any]) -> str:
    ok = (
        metric["cross_pearson"] >= float(criteria["cross_pearson_min"])
        and metric["cross_nrmse"] <= float(criteria["cross_nrmse_max"])
        and float(criteria["energy_min"]) <= metric["cross_energy"] <= float(criteria["energy_max"])
        and np.isfinite(improve_fraction)
        and improve_fraction >= float(criteria["improve_fraction_min"])
    )
    if ok:
        return "yes"
    if metric["cross_pearson"] >= float(criteria["partial_pearson_min"]):
        return "partial"
    return "no"


def verdict_q3(metric: Mapping[str, float], gain_ratio: float, teacher_pearson: float,
               criteria: Mapping[str, Any]) -> str:
    ok = (
        metric["cross_pearson"] >= float(criteria["cross_pearson_min"])
        and metric["cross_nrmse"] <= float(criteria["cross_nrmse_max"])
        and np.isfinite(gain_ratio)
        and gain_ratio >= float(criteria["gain_fraction_min"])
        and teacher_pearson >= float(criteria["teacher_pearson_min"])
    )
    if ok:
        return "yes"
    if (metric["cross_pearson"] >= float(criteria["partial_pearson_min"])
            or (np.isfinite(gain_ratio) and gain_ratio >= float(criteria["partial_gain_fraction_min"]))):
        return "partial"
    return "no"


# ---------------------------------------------------------------------------
# lambda_J pilot (Validation only)
# ---------------------------------------------------------------------------
def run_lambda_pilot(cfg: Mapping[str, Any], device: torch.device, dtype: torch.dtype,
                     logger=None) -> Dict[str, Any]:
    logger = logger or get_logger()
    pilot_cfg = cfg["m3"]["lambda_pilot"]
    family = str(pilot_cfg["family"])
    seed = int(pilot_cfg["seed"])
    grid = [float(v) for v in pilot_cfg["lambda_grid"]]
    max_degradation = float(pilot_cfg["max_dsm_degradation"])
    schedule = VPSchedule.from_config(cfg)
    family_cfg, dgp, splits, oracle = _build(cfg, family, seed, device, dtype)
    mask = compute_informative_levels(oracle, splits, schedule, family_cfg)
    repo_root = Path(cfg["run"]["repo_root"]).resolve()
    reports_dir = Path(cfg["run"]["reports_dir"])
    rows: List[Dict[str, Any]] = []

    with RunContext.create(family_cfg, seed, cfg["run"]["artifacts_dir"], repo_root=repo_root,
                           tag="m3_lambda_pilot") as ctx:
        trainer = DiffusionTrainer(family_cfg, splits, seed, device, dtype, logger=logger)
        result = trainer.fit()
        provider = DiffusionProvider(result.model)
        evaluation = _evaluate(provider, oracle, splits, schedule, family_cfg, "val", mask["mask"], device, dtype)
        baseline = {
            "lambda_j": 0.0,
            "cross_pearson": evaluation["overall"]["cross_pearson"],
            "cross_nrmse": evaluation["overall"]["cross_nrmse"],
            "cross_energy": evaluation["overall"]["cross_energy"],
            "val_dsm": float(result.history[-1]["val_dsm"]),
            "best_step": result.best_step,
        }
        rows.append(baseline)
        logger.info("[pilot] lambda=0 baseline: crossP=%.4f NRMSE=%.4f valDSM=%.4f",
                    baseline["cross_pearson"], baseline["cross_nrmse"], baseline["val_dsm"])
        for lam in grid:
            trainer = DiffusionTrainer(
                family_cfg, splits, seed, device, dtype, logger=logger,
                jacobian_target=OracleJacobianTarget(oracle), lambda_j=lam,
            )
            result = trainer.fit()
            provider = DiffusionProvider(result.model)
            evaluation = _evaluate(provider, oracle, splits, schedule, family_cfg, "val", mask["mask"], device, dtype)
            row = {
                "lambda_j": lam,
                "cross_pearson": evaluation["overall"]["cross_pearson"],
                "cross_nrmse": evaluation["overall"]["cross_nrmse"],
                "cross_energy": evaluation["overall"]["cross_energy"],
                "val_dsm": float(result.history[-1]["val_dsm"]),
                "best_step": result.best_step,
                "val_jacobian": float(result.history[-1]["val_jacobian"]),
                "grad_diagnostics_last": result.grad_diagnostics[-1] if result.grad_diagnostics else None,
            }
            rows.append(row)
            logger.info("[pilot] lambda=%.4g crossP=%.4f NRMSE=%.4f valDSM=%.4f", lam,
                        row["cross_pearson"], row["cross_nrmse"], row["val_dsm"])

        valid = [row for row in rows[1:] if row["val_dsm"] <= baseline["val_dsm"] * (1.0 + max_degradation)]
        chosen = min(valid, key=lambda row: row["cross_nrmse"]) if valid else None
        chosen_lambda = float(chosen["lambda_j"]) if chosen is not None else 0.0
        record = {
            "phase": "m3_lambda_pilot",
            "family": family,
            "seed": seed,
            "split": "val",
            "config_hash": ctx.manifest["config_hash"],
            "git": ctx.manifest["git"],
            "baseline": baseline,
            "rows": rows,
            "max_dsm_degradation": max_degradation,
            "valid_candidates": [float(row["lambda_j"]) for row in valid],
            "chosen_lambda": chosen_lambda,
            "criterion": "min Val cross-NRMSE subject to Val DSM degradation <= max_dsm_degradation",
        }
        ctx.write_metrics("m3_lambda_pilot", record)
    out_dir = reports_dir / "results" / "m3"
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "lambda_pilot.json", record)
    logger.info("[pilot] chosen lambda_J = %g (valid=%s)", chosen_lambda,
                record["valid_candidates"])
    return record


# ---------------------------------------------------------------------------
# arms A-D with final Test evaluation
# ---------------------------------------------------------------------------
def run_arms(cfg: Mapping[str, Any], lambda_j: float, families: Sequence[str], seeds: Sequence[int],
             device: torch.device, dtype: torch.dtype, logger=None) -> Dict[str, Any]:
    logger = logger or get_logger()
    schedule = VPSchedule.from_config(cfg)
    bands = cfg["eval"]["bands"]
    arm_cfg = cfg["m3"]["arms"]
    criteria = cfg["m3"]["criteria"]
    repo_root = Path(cfg["run"]["repo_root"]).resolve()
    reports_dir = Path(cfg["run"]["reports_dir"])
    out_dir = reports_dir / "results" / "m3"
    out_dir.mkdir(parents=True, exist_ok=True)
    logger.info("M3 arms: lambda_J=%g families=%s seeds=%s device=%s", lambda_j, families, seeds, device)

    arm_records: Dict[str, Dict[str, Any]] = {}
    teacher_records: Dict[str, Dict[str, Any]] = {}
    for family in families:
        for seed in seeds:
            t0 = time.time()
            family_cfg, dgp, splits, oracle = _build(cfg, family, seed, device, dtype)
            mask = compute_informative_levels(oracle, splits, schedule, family_cfg)
            with RunContext.create(family_cfg, seed, cfg["run"]["artifacts_dir"],
                                   repo_root=repo_root, tag=f"m3_{family}") as ctx:
                # --- frozen data-driven teacher (Train only) -----------------
                teacher_trainer = TeacherTrainer(family_cfg, splits, seed, device, dtype, logger=logger)
                teacher_result = teacher_trainer.fit()
                teacher_model = teacher_result.model
                ctx.save_checkpoint(
                    {
                        "phase": "m3_teacher",
                        "family": family,
                        "model_state": teacher_result.state_dict,
                        "best_val": teacher_result.best_val,
                        "best_step": teacher_result.best_step,
                    },
                    filename="teacher.pt",
                )
                teacher_provider = TeacherProvider(teacher_model)
                teacher_eval = _evaluate(
                    teacher_provider, oracle, splits, schedule, family_cfg, "test", mask["mask"],
                    device, dtype, allow_test=True,
                )
                teacher_record = {
                    "phase": "m3_teacher",
                    "arm": "teacher",
                    "family": family,
                    "seed": int(seed),
                    "lambda_j": 0.0,
                    "train": {"best_step": teacher_result.best_step, "best_val": teacher_result.best_val},
                    "jacobian": teacher_eval,
                    "elapsed_sec": round(time.time() - t0, 1),
                }
                teacher_records[f"{family}_s{seed}"] = teacher_record
                write_json(out_dir / f"{family}_s{seed}_teacher.json", teacher_record)

                for arm_key in ("A", "B", "C", "D"):
                    spec = arm_cfg[arm_key]
                    target_kind = str(spec["jacobian_target"])
                    target = None
                    if target_kind == "oracle":
                        target = OracleJacobianTarget(oracle)
                    elif target_kind == "teacher":
                        target = TeacherJacobianTarget(teacher_model)
                    arm_lambda = 0.0 if target_kind == "none" else float(lambda_j)

                    if arm_key in ("A", "B", "C"):
                        trainer = DiffusionTrainer(
                            family_cfg, splits, seed, device, dtype, logger=logger,
                            jacobian_target=target, lambda_j=arm_lambda,
                        )
                        result = trainer.fit()
                        provider = DiffusionProvider(result.model)
                        grad_diag = result.grad_diagnostics
                        history = result.history
                    else:
                        trainer = TeacherTrainer(
                            family_cfg, splits, seed, device, dtype, logger=logger,
                            jacobian_target=target, lambda_j=arm_lambda,
                        )
                        result = trainer.fit()
                        provider = TeacherProvider(result.model)
                        grad_diag = []
                        history = result.history

                    ctx.save_checkpoint(
                        {
                            "phase": f"m3_arm_{arm_key}",
                            "family": family,
                            "model_state": result.state_dict,
                            "best_val": result.best_val,
                            "best_step": result.best_step,
                            "lambda_j": arm_lambda,
                        },
                        filename=f"arm_{arm_key}.pt",
                    )
                    evaluation = _evaluate(
                        provider, oracle, splits, schedule, family_cfg, "test", mask["mask"],
                        device, dtype, allow_test=True,
                    )
                    record = {
                        "phase": "m3_arms",
                        "arm": arm_key,
                        "arm_name": spec["name"],
                        "family": family,
                        "seed": int(seed),
                        "lambda_j": arm_lambda,
                        "config_hash": ctx.manifest["config_hash"],
                        "git": ctx.manifest["git"],
                        "device": str(device),
                        "train": {
                            "best_val": result.best_val,
                            "best_step": result.best_step,
                            "history": history,
                            "grad_diagnostics": grad_diag,
                        },
                        "jacobian": evaluation,
                        "elapsed_sec": round(time.time() - t0, 1),
                    }
                    arm_records[f"{family}_s{seed}_{arm_key}"] = record
                    write_json(out_dir / f"{family}_s{seed}_{arm_key}.json", record)
                    overall = evaluation["overall"]
                    logger.info("[m3 %s s%d %s] crossP=%.4f NRMSE=%.4f E=%.3f AUROC=%.3f",
                                family, seed, arm_key, overall["cross_pearson"],
                                overall["cross_nrmse"], overall["cross_energy"],
                                evaluation["detection"]["auroc"])

    summary = _aggregate(arm_records, teacher_records, cfg, families, seeds, bands)
    write_json(out_dir / "m3_summary.json", summary)
    _write_csv(out_dir / "m3_arm_metrics.csv", arm_records, teacher_records)
    logger.info("M3 done: arms summary -> reports/results/m3/m3_summary.json")
    return {"records": arm_records, "teacher_records": teacher_records, "summary": summary}


def _aggregate(arm_records: Mapping[str, Mapping[str, Any]],
               teacher_records: Mapping[str, Mapping[str, Any]],
               cfg: Mapping[str, Any], families: Sequence[str], seeds: Sequence[int],
               bands: Mapping[str, Sequence[int]]) -> Dict[str, Any]:
    criteria = cfg["m3"]["criteria"]
    metrics = list(METRIC_KEYS) + list(BAND_KEYS)
    rows = [_flatten_record(record) for record in arm_records.values()]
    teacher_rows = [_flatten_record(record) for record in teacher_records.values()]
    arms_summary: Dict[str, Any] = {}
    for arm_key in ("A", "B", "C", "D"):
        arm_rows = [row for row in rows if row["arm"] == arm_key]
        per_family = summarize_rows(arm_rows, metrics, "family")
        overall = {metric: macro_average(per_family, families, metric) for metric in metrics}
        arms_summary[arm_key] = {"per_family": per_family, "overall": overall}
    teacher_per_family = summarize_rows(teacher_rows, metrics, "family")
    teacher_overall = {metric: macro_average(teacher_per_family, families, metric) for metric in metrics}

    # ---- pre-registered verdicts -----------------------------------------
    def _records(arm_key: str) -> List[Dict[str, Any]]:
        return [record for record in arm_records.values() if record["arm"] == arm_key]

    records_a = _records("A")
    records_b = _records("B")
    records_c = _records("C")
    improve_fraction = _improvement_fraction(records_a, records_b, bands)
    gain = _gain_ratio(records_a, records_b, records_c, families)

    verdicts: Dict[str, Any] = {"q1": {}, "q2": {}, "q3": {}}
    for arm_key, question in (("A", "q1"), ("B", "q2")):
        target_records = records_a if arm_key == "A" else records_b
        for family in families:
            values = [float(rec["jacobian"]["overall"]["cross_pearson"]) for rec in target_records
                      if rec["family"] == family]
            nrmse = [float(rec["jacobian"]["overall"]["cross_nrmse"]) for rec in target_records
                     if rec["family"] == family]
            energy = [float(rec["jacobian"]["overall"]["cross_energy"]) for rec in target_records
                      if rec["family"] == family]
            metric = {"cross_pearson": float(np.mean(values)), "cross_nrmse": float(np.mean(nrmse)),
                      "cross_energy": float(np.mean(energy))}
            if question == "q1":
                verdicts["q1"][family] = verdict_q1(metric, criteria["q1"])
            else:
                family_a = [rec for rec in records_a if rec["family"] == family]
                family_b = [rec for rec in records_b if rec["family"] == family]
                fraction = _improvement_fraction(family_a, family_b, bands)
                verdicts["q2"][family] = verdict_q2(metric, fraction, criteria["q2"])
    for family in families:
        pearson = arms_summary["C"]["per_family"][family]["cross_pearson"]["mean"]
        nrmse = arms_summary["C"]["per_family"][family]["cross_nrmse"]["mean"]
        teacher_pearson = teacher_per_family[family]["cross_pearson"]["mean"]
        metric = {"cross_pearson": pearson, "cross_nrmse": nrmse}
        verdicts["q3"][family] = verdict_q3(metric, gain[family], teacher_pearson, criteria["q3"])
    verdicts["q1"]["overall"] = verdict_q1(
        {"cross_pearson": arms_summary["A"]["overall"]["cross_pearson"]["mean"],
         "cross_nrmse": arms_summary["A"]["overall"]["cross_nrmse"]["mean"]}, criteria["q1"])
    verdicts["q2"]["overall"] = verdict_q2(
        {"cross_pearson": arms_summary["B"]["overall"]["cross_pearson"]["mean"],
         "cross_nrmse": arms_summary["B"]["overall"]["cross_nrmse"]["mean"],
         "cross_energy": arms_summary["B"]["overall"]["cross_energy"]["mean"]},
        improve_fraction, criteria["q2"])
    verdicts["q3"]["overall"] = verdict_q3(
        {"cross_pearson": arms_summary["C"]["overall"]["cross_pearson"]["mean"],
         "cross_nrmse": arms_summary["C"]["overall"]["cross_nrmse"]["mean"]},
        gain["overall"], teacher_overall["cross_pearson"]["mean"], criteria["q3"])

    return {
        "phase": "m3_arms",
        "evaluation_split": "test",
        "lambda_j": float(cfg["diffusion"]["jacobian"]["lambda_j"]),
        "criteria": criteria,
        "arms": arms_summary,
        "teacher": {"per_family": teacher_per_family, "overall": teacher_overall},
        "verdicts": verdicts,
        "q2_improvement_fraction": improve_fraction,
        "q3_gain_ratio": gain,
        "rows": rows,
        "teacher_rows": teacher_rows,
    }


def _write_csv(path: Path, arm_records: Mapping[str, Mapping[str, Any]],
               teacher_records: Mapping[str, Mapping[str, Any]]) -> None:
    rows = [_flatten_record(record) for record in list(arm_records.values()) + list(teacher_records.values())]
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def run(cfg: Mapping[str, Any], families: Optional[Sequence[str]] = None,
        seeds: Optional[Sequence[int]] = None, device_name: Optional[str] = None,
        logger=None, run_pilot: bool = True) -> Dict[str, Any]:
    logger = logger or get_logger()
    families = list(families or cfg["data"]["families"])
    seeds = list(seeds or cfg["run"]["seeds"])
    device = resolve_device(device_name or cfg["run"]["device"])
    dtype = resolve_dtype(cfg["run"]["dtype"])
    lambda_j = float(cfg["diffusion"]["jacobian"]["lambda_j"])
    pilot_record = None
    if run_pilot or lambda_j <= 0.0:
        pilot_record = run_lambda_pilot(cfg, device, dtype, logger=logger)
        lambda_j = float(pilot_record["chosen_lambda"])
    cfg = deep_merge(cfg, {"diffusion": {"jacobian": {"lambda_j": lambda_j}}})
    arms = run_arms(cfg, lambda_j, families, seeds, device, dtype, logger=logger)
    return {"lambda_j": lambda_j, "pilot": pilot_record, **arms}
