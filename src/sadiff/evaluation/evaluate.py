"""Multi-noise-scale evaluation of score/Jacobian accuracy and dependency detection.

Design decisions (docs/PROTOCOL.md §5-§6):

- evaluation samples are *fixed*: conditions come from a split with a deterministic
  RNG seed per target, noise samples ``eps`` from a deterministic RNG per
  (target, level), so every model is evaluated on exactly the same inputs;
- headline aggregates use only **informative levels** whose oracle cross-RMS is
  above ``eval.informative_rms_threshold`` (mask computed on **Val**, never Test);
- primary metrics are cross-node Jacobian Pearson / normalised RMSE / energy ratio;
  dependency AUROC/AUPRC over the 20 cross-node pairs is a secondary observation.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import Tensor

from ..data.oracle import Oracle
from ..data.splits import SplitData
from ..evaluation.metrics import auroc_auprc, band_index, energy_ratio, normalized_rmse, pearson
from ..models.schedule import VPSchedule


# ---------------------------------------------------------------------------
# deterministic evaluation inputs
# ---------------------------------------------------------------------------
def fixed_conditions(
    splits: SplitData, split: str, target: int, n: int, eval_seed: int, allow_test: bool = False
) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(int(eval_seed) + 101 * int(target))
    cond, values = splits.sample_conditions(
        split, int(target), int(n), rng, torch.device("cpu"), torch.float64, allow_test=allow_test
    )
    return cond.numpy(), values.numpy()


def fixed_noise(n: int, level: int, target: int, eval_seed: int) -> np.ndarray:
    gen = torch.Generator()
    gen.manual_seed(int(eval_seed) + 100003 * int(level) + 7 * int(target) + 1)
    return torch.randn(int(n), generator=gen, dtype=torch.float64).numpy()


def grid_arrays(schedule: VPSchedule, device: torch.device, dtype: torch.dtype) -> Tuple[np.ndarray, np.ndarray]:
    alphas, sigmas = schedule.grid(device, dtype)
    return alphas.cpu().numpy().astype(np.float64), sigmas.cpu().numpy().astype(np.float64)


# ---------------------------------------------------------------------------
# informative level mask (Val + oracle only)
# ---------------------------------------------------------------------------
def compute_informative_levels(
    oracle: Oracle,
    splits: SplitData,
    schedule: VPSchedule,
    cfg: Mapping[str, Any],
) -> Dict[str, Any]:
    eval_cfg = cfg["eval"]
    n_probe = int(eval_cfg.get("n_probe", 512))
    eval_seed = int(eval_cfg["seed"])
    threshold = float(eval_cfg["informative_rms_threshold"])
    n_nodes = oracle.n_nodes
    n_levels = schedule.n_levels
    alphas, sigmas = grid_arrays(schedule, oracle.device, oracle.dtype)

    total = np.zeros(n_levels, dtype=np.float64)
    count = 0
    for target in range(n_nodes):
        cond, y = fixed_conditions(splits, "val", target, n_probe, eval_seed)
        c = torch.tensor(cond, dtype=oracle.dtype, device=oracle.device)
        y_t = torch.tensor(y, dtype=oracle.dtype, device=oracle.device)
        cross = [j for j in range(n_nodes) if j != target]
        for level in range(n_levels):
            eps = torch.tensor(fixed_noise(n_probe, level, target, eval_seed),
                               dtype=oracle.dtype, device=oracle.device)
            u = alphas[level] * y_t + sigmas[level] * eps
            _, jac = oracle.noised_score_and_jacobian(target, u, c, float(alphas[level]), float(sigmas[level]))
            cross_j = jac[:, cross].detach().cpu().numpy()
            total[level] += float((cross_j ** 2).sum())
            count += int(cross_j.size)
    rms = np.sqrt(total / max(count, 1))
    mask = rms >= threshold
    return {
        "level_rms": [float(v) for v in rms],
        "mask": [int(v) for v in mask],
        "informative_levels": [int(k) for k in range(n_levels) if mask[k]],
        "threshold": threshold,
        "n_probe": n_probe,
        "split": "val",
    }


# ---------------------------------------------------------------------------
# score / Jacobian evaluation
# ---------------------------------------------------------------------------
def _band_aggregate(per_level: List[Dict[str, float]], bands: Mapping[str, Sequence[int]],
                    levels: Sequence[int], informative_levels: Sequence[int]) -> Dict[str, Dict[str, float]]:
    """Band averages **intersected with the informative-level mask** (PROTOCOL §6.3)."""
    informative = set(int(v) for v in informative_levels)
    result: Dict[str, Dict[str, float]] = {}
    for name, (lo, hi) in bands.items():
        rows = [row for row, level in zip(per_level, levels)
                if int(level) in informative and int(lo) <= level < int(hi)]
        if not rows:
            continue
        keys = [k for k in rows[0] if k != "level"]
        result[str(name)] = {k: float(np.mean([row[k] for row in rows])) for k in keys}
    return result


def evaluate_jacobians(
    provider,
    oracle: Oracle,
    splits: SplitData,
    schedule: VPSchedule,
    cfg: Mapping[str, Any],
    split: str,
    informative_mask: Optional[Sequence[int]] = None,
    provider_device: Optional[torch.device] = None,
    provider_dtype: torch.dtype = torch.float32,
    allow_test: bool = False,
) -> Dict[str, Any]:
    """Evaluate a score/Jacobian provider against the oracle on ``split``.

    Returns per-level, per-band and overall metrics plus the dependency matrix.
    ``split`` is ``"val"`` for M1/M2 and ``"test"`` only for the final M3 evaluation
    (which must pass ``allow_test=True``).
    """
    if split == "test" and not allow_test:
        raise PermissionError("refusing to evaluate on Test: pass allow_test=True only for the final M3 run")
    eval_cfg = cfg["eval"]
    n_samples = int(eval_cfg["n_samples"])
    eval_seed = int(eval_cfg["seed"])
    bands = eval_cfg["bands"]
    prov_device = provider_device or torch.device("cpu")
    n_nodes = oracle.n_nodes
    n_levels = schedule.n_levels
    alphas, sigmas = grid_arrays(schedule, oracle.device, oracle.dtype)
    levels = list(range(n_levels))
    if informative_mask is None:
        informative_mask = [1] * n_levels
    mask = np.asarray(informative_mask, dtype=bool)

    per_level: List[Dict[str, float]] = []
    per_target_level: List[Dict[str, float]] = []
    dep_sum = np.zeros((n_nodes, n_nodes), dtype=np.float64)     # [src, dst]
    dep_count = np.zeros((n_nodes, n_nodes), dtype=np.float64)
    for level in levels:
        cross_p, cross_n, cross_e, full_p, full_n, score_rmse, score_p = [], [], [], [], [], [], []
        active_targets = 0
        for target in range(n_nodes):
            cond, y = fixed_conditions(splits, split, target, n_samples, eval_seed, allow_test=allow_test)
            cross = [j for j in range(n_nodes) if j != target]
            eps = fixed_noise(n_samples, level, target, eval_seed)

            c_prov = torch.tensor(cond, dtype=provider_dtype, device=prov_device)
            y_prov = torch.tensor(y, dtype=provider_dtype, device=prov_device)
            t_prov = torch.full((n_samples,), int(target), dtype=torch.long, device=prov_device)
            eps_prov = torch.tensor(eps, dtype=provider_dtype, device=prov_device)
            u_prov = float(alphas[level]) * y_prov + float(sigmas[level]) * eps_prov
            s_pred, jac_pred = provider(u_prov, c_prov, t_prov, float(alphas[level]), float(sigmas[level]))
            s_pred_np = s_pred.detach().cpu().numpy().astype(np.float64)
            jac_pred_np = jac_pred.detach().cpu().numpy().astype(np.float64)

            c_oracle = torch.tensor(cond, dtype=oracle.dtype, device=oracle.device)
            y_oracle = torch.tensor(y, dtype=oracle.dtype, device=oracle.device)
            eps_oracle = torch.tensor(eps, dtype=oracle.dtype, device=oracle.device)
            u_oracle = float(alphas[level]) * y_oracle + float(sigmas[level]) * eps_oracle
            s_star, jac_star = oracle.noised_score_and_jacobian(target, u_oracle, c_oracle,
                                                                float(alphas[level]), float(sigmas[level]))
            s_star_np = s_star.detach().cpu().numpy().astype(np.float64)
            jac_star_np = jac_star.detach().cpu().numpy().astype(np.float64)

            # Targets whose oracle cross-Jacobian is identically zero carry no
            # information for correlation/NRMSE/energy aggregation (0/0), so they are
            # excluded from those cross metrics but still counted in the dependency
            # matrix (spurious sensitivity there is a false positive signal).
            oracle_cross_norm = float(np.sqrt(np.mean(jac_star_np[:, cross] ** 2)))
            if oracle_cross_norm > 1e-10:
                cp = pearson(jac_pred_np[:, cross], jac_star_np[:, cross])
                cn = normalized_rmse(jac_pred_np[:, cross], jac_star_np[:, cross])
                ce = energy_ratio(jac_pred_np[:, cross], jac_star_np[:, cross])
                cross_p.append(cp)
                cross_n.append(cn)
                cross_e.append(ce)
                active_targets += 1
                per_target_level.append({
                    "target": int(target),
                    "level": int(level),
                    "cross_pearson": float(cp),
                    "cross_nrmse": float(cn),
                    "cross_energy": float(ce),
                })
            full_p.append(pearson(jac_pred_np, jac_star_np))
            full_n.append(normalized_rmse(jac_pred_np, jac_star_np))
            score_rmse.append(float(np.sqrt(np.mean((s_pred_np - s_star_np) ** 2))))
            score_p.append(pearson(s_pred_np, s_star_np))

            if mask[level]:
                dep_sum[:, target] += (jac_pred_np ** 2).mean(axis=0)
                dep_count[:, target] += 1.0

        per_level.append({
            "level": int(level),
            "cross_pearson": float(np.mean(cross_p)) if cross_p else float("nan"),
            "cross_nrmse": float(np.mean(cross_n)) if cross_n else float("nan"),
            "cross_energy": float(np.mean(cross_e)) if cross_e else float("nan"),
            "full_pearson": float(np.mean(full_p)),
            "full_nrmse": float(np.mean(full_n)),
            "score_rmse": float(np.mean(score_rmse)),
            "score_pearson": float(np.mean(score_p)),
            "n_active_targets": int(active_targets),
        })

    informative_levels = [k for k in levels if mask[k]]
    if informative_levels:
        rows = [row for row in per_level if mask[int(row["level"])]]
        overall = {k: float(np.mean([row[k] for row in rows])) for k in rows[0] if k != "level"}
    else:
        overall = {}
    dep = np.divide(dep_sum, np.maximum(dep_count, 1.0))

    cross_mask = np.ones((n_nodes, n_nodes), dtype=bool)
    np.fill_diagonal(cross_mask, False)
    labels = oracle.true_adjacency()[cross_mask]
    detection = auroc_auprc(dep[cross_mask], labels)
    detection["min_true_edge_D"] = float(dep[cross_mask][labels > 0.5].min()) if (labels > 0.5).any() else float("nan")
    detection["max_nontrue_edge_D"] = float(dep[cross_mask][labels < 0.5].max()) if (labels < 0.5).any() else float("nan")

    return {
        "split": split,
        "n_samples": n_samples,
        "levels": levels,
        "informative_levels": informative_levels,
        "per_level": per_level,
        "per_target_level": per_target_level,
        "per_band": _band_aggregate(per_level, bands, levels, informative_levels),
        "overall": overall,
        "detection": detection,
        "dependency_matrix": dep.tolist(),
    }


# ---------------------------------------------------------------------------
# teacher density evaluation (M1)
# ---------------------------------------------------------------------------
def evaluate_teacher_density(
    model,
    oracle: Oracle,
    splits: SplitData,
    cfg: Mapping[str, Any],
    split: str,
    device: torch.device,
    dtype: torch.dtype,
) -> Dict[str, Any]:
    """NLL of the teacher vs the oracle conditional NLL on ``split``."""
    from ..models.mdn import teacher_nll

    eval_cfg = cfg["eval"]
    n_samples = int(eval_cfg["n_samples"])
    eval_seed = int(eval_cfg["seed"])
    rng = np.random.default_rng(int(eval_seed) + 555)
    cond, values, target = splits.sample_batch(split, n_samples, rng, device, dtype)
    model.eval()
    with torch.no_grad():
        nll_teacher = float(teacher_nll(model, cond, target, values))
    oracle_lp = oracle.batch_conditional_log_prob(
        values.detach().cpu(), cond.detach().cpu(), target.detach().cpu()
    ).detach().cpu().numpy()
    nll_oracle = float(-np.mean(oracle_lp))
    gap = nll_teacher - nll_oracle
    # oracle log-prob is in float64; teacher NLL is float32 loss -> convert consistently
    return {
        "split": split,
        "n_samples": n_samples,
        "nll_teacher": nll_teacher,
        "nll_oracle": nll_oracle,
        "nll_gap": gap,
    }
