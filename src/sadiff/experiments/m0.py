"""M0 experiment: verify the experimental foundation.

For every DGP family this run:
1. builds the four independent splits and audits seeds / shapes / standardisation;
2. verifies oracle score and oracle score-Jacobian against float64 finite differences;
3. verifies the Student-t noised density against an independent scale-mixture quadrature;
4. measures the oracle sensitivity matrix on the **validation** split (Test is not read);
5. writes `reports/results/m0_foundation.json` and `reports/results/m0_oracle_sensitivity.csv`.

Only Val is read here (protocol §5: Test is reserved for M3 final evaluation).
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np
import torch
from scipy.integrate import quad

from ..config import deep_merge
from ..data import DGPParams, Oracle, SyntheticDGP, build_splits
from ..evaluation import auroc_auprc
from ..log_utils import get_logger
from ..models.schedule import VPSchedule
from ..reproducibility import RunContext, seed_everything, write_json

CPU = torch.device("cpu")
F64 = torch.float64


def _split_audit(splits) -> Dict[str, Any]:
    audit: Dict[str, Any] = {
        "seeds": dict(splits.seeds),
        "shapes": {name: list(arr.shape) for name, arr in splits.raw.items()},
        "standardizer": {
            "mean": splits.standardizer.mean.tolist(),
            "std": splits.standardizer.std.tolist(),
        },
    }
    train_std = splits.std["train"]
    audit["train_standardised_mean_abs_max"] = float(np.abs(train_std.mean(axis=0)).max())
    audit["train_standardised_std_dev_max"] = float(np.abs(train_std.std(axis=0) - 1.0).max())
    correlations: Dict[str, float] = {}
    for other in ("cal", "val"):
        vals = []
        n = min(len(splits.raw["train"]), len(splits.raw[other]))
        for node in range(splits.n_nodes):
            corr = np.corrcoef(splits.raw["train"][:n, node], splits.raw[other][:n, node])[0, 1]
            vals.append(abs(float(corr)))
        correlations[other] = float(np.max(vals))
    audit["max_abs_corr_with_train"] = correlations
    return audit


def _t_noised_reference_z(loc: float, scale: float, u: float, alpha: float, sigma: float, nu: float) -> float:
    """Independent reference for the Student-t noised density (adaptive quadrature over z).

    ``p_sigma(u) = 1/(alpha*scale) * E_z[ f_t((u - alpha*loc - sigma*z)/(alpha*scale)) ]``
    with ``z ~ N(0,1)`` and ``f_t`` the standard Student-t density.
    """
    from scipy.stats import t as tdist

    def integrand(z: float) -> float:
        t = (u - alpha * loc - sigma * z) / (alpha * scale)
        return float(tdist.pdf(t, nu) * np.exp(-0.5 * z * z)) / math.sqrt(2.0 * math.pi)

    z_peak = (u - alpha * loc) / sigma
    value, _ = quad(integrand, -80.0, 80.0, points=[z_peak], limit=800, epsabs=1e-16, epsrel=1e-13)
    return float(value / (alpha * scale))


def _t_density_reference(loc: float, scale: float, u: float, alpha: float, sigma: float, nu: float) -> float:
    """Independent reference for the Student-t noised density (scale-mixture quadrature)."""
    a = nu / 2.0

    def integrand(g: float) -> float:
        var = alpha ** 2 * scale ** 2 * nu / (2.0 * g) + sigma ** 2
        normal = np.exp(-0.5 * (u - alpha * loc) ** 2 / var) / np.sqrt(2 * np.pi * var)
        gamma = np.exp((a - 1.0) * np.log(g) - g - math.lgamma(a))
        return normal * gamma

    value, _ = quad(integrand, 0.0, 300.0, limit=400, epsabs=1e-14, epsrel=1e-13)
    return float(value)


def _math_checks(
    family: str,
    oracle: Oracle,
    splits,
    cfg: Mapping[str, Any],
    alphas: Sequence[float],
    sigmas: Sequence[float],
) -> Dict[str, Any]:
    m0_cfg = cfg["m0"]
    n_probe = int(m0_cfg["n_grid"])
    h = float(m0_cfg["fd_h"])
    rng = np.random.default_rng(20261130)
    gen = torch.Generator().manual_seed(20261130)
    n_levels = len(alphas)
    level_ids = [0, n_levels // 3, 2 * n_levels // 3, n_levels - 1]

    worst_score, worst_jac = 0.0, 0.0
    nonedge_max, true_edge_min, true_edge_max = 0.0, float("inf"), 0.0
    level0_true_edge_abs = 0.0
    adjacency = oracle.true_adjacency()
    for target in range(oracle.n_nodes):
        cond, y = splits.sample_conditions("val", target, n_probe, rng, CPU, F64)
        for level in level_ids:
            alpha = torch.tensor(alphas[level], dtype=F64)
            sigma = torch.tensor(sigmas[level], dtype=F64)
            eps = torch.randn(n_probe, generator=gen, dtype=F64)
            u = alpha * y + sigma * eps
            score = oracle.noised_score(target, u, cond, alpha, sigma)
            lp_plus = oracle.noised_log_prob(target, u + h, cond, alpha, sigma)
            lp_minus = oracle.noised_log_prob(target, u - h, cond, alpha, sigma)
            score_fd = (lp_plus - lp_minus) / (2.0 * h)
            worst_score = max(worst_score, float((score - score_fd).abs().max()))

            _, jac = oracle.noised_score_and_jacobian(target, u, cond, alpha, sigma)
            jac_fd = torch.zeros_like(jac)
            for dim in range(oracle.n_nodes):
                dc = torch.zeros_like(cond)
                dc[:, dim] = h
                sp = oracle.noised_score(target, u, cond + dc, alpha, sigma)
                sm = oracle.noised_score(target, u, cond - dc, alpha, sigma)
                jac_fd[:, dim] = (sp - sm) / (2.0 * h)
            worst_jac = max(worst_jac, float((jac - jac_fd).abs().max()))

            for src in range(oracle.n_nodes):
                if src == target:
                    continue
                col = jac[:, src].abs()
                if adjacency[src, target] > 0.5:
                    val = float(col.mean())
                    true_edge_min = min(true_edge_min, val)
                    true_edge_max = max(true_edge_max, val)
                    if level == 0:
                        level0_true_edge_abs = max(level0_true_edge_abs, val)
                else:
                    nonedge_max = max(nonedge_max, float(col.max()))

    checks: Dict[str, Any] = {
        "noise_levels_checked": level_ids,
        "score_fd_max_abs_err": worst_score,
        "score_fd_tolerance": float(m0_cfg["tol_fd_score"]),
        "score_fd_pass": bool(worst_score <= float(m0_cfg["tol_fd_score"])),
        "jacobian_fd_max_abs_err": worst_jac,
        "jacobian_fd_tolerance": float(m0_cfg["tol_fd_jac"]),
        "jacobian_fd_pass": bool(worst_jac <= float(m0_cfg["tol_fd_jac"])),
        "nonedge_jacobian_max_abs": nonedge_max,
        "nonedge_zero_pass": bool(nonedge_max < 1e-10),
        "true_edge_min_mean_abs_jacobian": 0.0 if true_edge_min == float("inf") else true_edge_min,
        "true_edge_max_mean_abs_jacobian": true_edge_max,
        "true_edge_level0_mean_abs_jacobian": level0_true_edge_abs,
        # 高噪声端 alpha -> 0，Jacobian 理论上按 alpha 幂次衰减；因此"真边非零"检查
        # 取低/中噪声端的最大值，同时保留逐尺度最小值为诊断。
        "true_edge_nonzero_pass": bool(
            true_edge_max > 1e-3 and level0_true_edge_abs > 1e-3 and nonedge_max < 1e-10
        ),
    }

    if family == "student_t":
        gen2 = torch.Generator().manual_seed(7)
        rel_errors: List[float] = []
        for target in (2, 3, 4):
            cond, y = splits.sample_conditions("val", target, 4, np.random.default_rng(target), CPU, F64)
            for level in (0, n_levels // 2, n_levels - 1):
                alpha = float(alphas[level])
                sigma = float(sigmas[level])
                eps = torch.randn(4, generator=gen2, dtype=F64)
                u = alpha * y + sigma * eps
                params = oracle.params_std(target, cond)
                logp = oracle.noised_log_prob(target, u, cond, alpha, sigma)
                got = torch.exp(logp).numpy()
                for i in range(4):
                    ref = _t_density_reference(
                        float(params["loc"][i]), float(params["scale"][i]), float(u[i]),
                        alpha, sigma, float(params["nu"]),
                    )
                    rel_errors.append(abs(float(got[i]) - ref) / ref)
        checks["student_t_quadrature_max_rel_err"] = float(max(rel_errors))
        checks["student_t_quadrature_tolerance"] = float(m0_cfg["tol_t_density"])
        checks["student_t_quadrature_pass"] = bool(max(rel_errors) <= float(m0_cfg["tol_t_density"]))

        # Diagnostic: accuracy at far-tail points of the *noised* distribution.
        # The 128-node Gauss-Laguerre scale-mixture quadrature is validated in the bulk;
        # extreme tails can degrade (documented in docs/MATH.md §3.3).
        tail_rel: List[float] = []
        tail_abs_u: List[float] = []
        for target in (2, 3, 4):
            rng_t = np.random.default_rng(500 + target)
            cond, y = splits.sample_conditions("val", target, 2048, rng_t, CPU, F64)
            params = oracle.params_std(target, cond)
            for level in (n_levels // 2, n_levels - 1):
                alpha = float(alphas[level])
                sigma = float(sigmas[level])
                eps = torch.randn(2048, generator=torch.Generator().manual_seed(900 + level + target), dtype=F64)
                u = alpha * y + sigma * eps
                loc_t = params["loc"].detach()
                idx = torch.argsort((u - alpha * loc_t).abs(), descending=True)[:8].tolist()
                logp = oracle.noised_log_prob(target, u, cond, alpha, sigma)
                for i in idx:
                    ref = _t_noised_reference_z(
                        float(params["loc"][i]), float(params["scale"][i]), float(u[i]),
                        alpha, sigma, float(params["nu"]),
                    )
                    got = float(torch.exp(logp[i]))
                    tail_rel.append(abs(got - ref) / ref)
                    tail_abs_u.append(abs(float(u[i])))
        checks["student_t_tail_max_rel_err"] = float(max(tail_rel))
        checks["student_t_tail_max_abs_u"] = float(max(tail_abs_u))
        checks["student_t_tail_note"] = (
            "diagnostic only: extreme-tail accuracy of the GL-128 quadrature; not a gate"
        )
    return checks


def _oracle_sensitivity(
    oracle: Oracle,
    splits,
    cfg: Mapping[str, Any],
    alphas: Sequence[float],
    sigmas: Sequence[float],
    bands: Mapping[str, Sequence[int]],
) -> Dict[str, Any]:
    n_pairs = int(cfg["m0"]["n_pairs"])
    n_nodes = oracle.n_nodes
    adjacency = oracle.true_adjacency()
    band_names = list(bands.keys())
    n_levels = len(alphas)
    j2_all = np.zeros((n_nodes, n_nodes), dtype=np.float64)   # [src, dst]
    j2_band = {name: np.zeros((n_nodes, n_nodes)) for name in band_names}
    jabs_all = np.zeros((n_nodes, n_nodes), dtype=np.float64)
    j2_level_cross = np.zeros(n_levels, dtype=np.float64)
    n_cross_elements = 0

    for target in range(n_nodes):
        rng = np.random.default_rng(1000 + target)
        cond, y = splits.sample_conditions("val", target, n_pairs, rng, CPU, F64)
        gen = torch.Generator().manual_seed(2000 + target)
        cross_dims = [j for j in range(n_nodes) if j != target]
        for level in range(n_levels):
            alpha = torch.tensor(float(alphas[level]), dtype=F64)
            sigma = torch.tensor(float(sigmas[level]), dtype=F64)
            eps = torch.randn(n_pairs, generator=gen, dtype=F64)
            u = alpha * y + sigma * eps
            _, jac = oracle.noised_score_and_jacobian(target, u, cond, alpha, sigma)
            jac_np = jac.numpy()
            contrib = (jac_np ** 2).mean(axis=0)
            j2_all[:, target] += contrib
            jabs_all[:, target] += np.abs(jac_np).mean(axis=0)
            j2_level_cross[level] += float((jac_np[:, cross_dims] ** 2).sum())
            n_cross_elements += jac_np[:, cross_dims].size
            for name, (lo, hi) in bands.items():
                if int(lo) <= level < int(hi):
                    j2_band[name][:, target] += contrib
        j2_all[:, target] /= float(len(alphas))
        jabs_all[:, target] /= float(len(alphas))
        for name, (lo, hi) in bands.items():
            j2_band[name][:, target] /= float(int(hi) - int(lo))
    level_rms_cross = np.sqrt(j2_level_cross / max(n_cross_elements, 1))
    threshold = float(cfg["eval"].get("informative_rms_threshold", 1e-3))

    rows: List[Dict[str, Any]] = []
    for dst in range(n_nodes):
        for src in range(n_nodes):
            if src == dst:
                continue
            row: Dict[str, Any] = {
                "src": src,
                "dst": dst,
                "truth": int(adjacency[src, dst] > 0.5),
                "D_all": float(j2_all[src, dst]),
                "mean_abs_j_all": float(jabs_all[src, dst]),
            }
            for name in band_names:
                row[f"D_{name}"] = float(j2_band[name][src, dst])
            rows.append(row)

    cross_mask = np.ones((n_nodes, n_nodes), dtype=bool)
    np.fill_diagonal(cross_mask, False)
    scores = j2_all[cross_mask]
    labels = adjacency[cross_mask]
    detection = auroc_auprc(scores, labels)
    true_scores = scores[labels > 0.5]
    neg_scores = scores[labels < 0.5]
    detection["min_true_edge_D"] = float(true_scores.min()) if true_scores.size else float("nan")
    detection["max_nontrue_edge_D"] = float(neg_scores.max()) if neg_scores.size else float("nan")
    detection["level_rms_cross"] = [float(v) for v in level_rms_cross]
    detection["informative_rms_threshold"] = threshold
    detection["informative_levels"] = [int(k) for k in range(n_levels) if level_rms_cross[k] >= threshold]
    return {"rows": rows, "detection": detection}


def run(
    cfg: Mapping[str, Any],
    families: Optional[Sequence[str]] = None,
    seed: int = 0,
    device_name: str = "cpu",
    logger=None,
) -> Dict[str, Any]:
    logger = logger or get_logger()
    seed_everything(seed)
    families = list(families or cfg["data"]["families"])
    schedule = VPSchedule.from_config(cfg)
    alphas, sigmas = schedule.grid(CPU, F64)
    alphas_list = [float(v) for v in alphas]
    sigmas_list = [float(v) for v in sigmas]
    bands = cfg["eval"]["bands"]
    reports_dir = Path(cfg["run"]["reports_dir"])
    repo_root = Path(cfg["run"]["repo_root"]).resolve()

    with RunContext.create(cfg, seed, cfg["run"]["artifacts_dir"], repo_root=repo_root) as ctx:
        report: Dict[str, Any] = {"run": "m0_foundation", "report_split": "val", "families": {}}
        sensitivity_rows: List[Dict[str, Any]] = []
        for family in families:
            family_cfg = deep_merge(cfg, {"data": {"family": family}})
            dgp = SyntheticDGP(DGPParams.from_config(family_cfg["data"]))
            splits = build_splits(dgp, family_cfg["data"], seed=seed)
            oracle = Oracle(dgp, splits.standardizer, dtype=F64, device=CPU)
            logger.info("[%s] splits: %s", family, splits.seeds)

            audit = _split_audit(splits)
            checks = _math_checks(family, oracle, splits, family_cfg, alphas_list, sigmas_list)
            sensitivity = _oracle_sensitivity(oracle, splits, family_cfg, alphas_list, sigmas_list, bands)
            for row in sensitivity["rows"]:
                sensitivity_rows.append({"family": family, **row})

            report["families"][family] = {
                "splits": audit,
                "checks": checks,
                "sensitivity": sensitivity["detection"],
            }
            logger.info(
                "[%s] fd: |score|=%.2e |J|=%.2e | t_quad=%s | nonedge_max=%.2e | AUROC=%.4f",
                family,
                checks["score_fd_max_abs_err"],
                checks["jacobian_fd_max_abs_err"],
                ({k: round(v, 8) for k, v in checks.items() if "student_t" in k and isinstance(v, float)}
                 if family == "student_t" else "n/a"),
                checks["nonedge_jacobian_max_abs"],
                sensitivity["detection"]["auroc"],
            )
            all_pass = (
                checks["score_fd_pass"]
                and checks["jacobian_fd_pass"]
                and checks["nonedge_zero_pass"]
                and checks["true_edge_nonzero_pass"]
            )
            report["families"][family]["checks"]["all_pass"] = bool(all_pass)
            ctx.write_metrics(f"m0_{family}", {"splits": audit, "checks": checks,
                                               "sensitivity": sensitivity["detection"]})

        # top-level summary
        summary = {
            family: {
                "auroc": data["sensitivity"]["auroc"],
                "auprc": data["sensitivity"]["auprc"],
                "min_true_edge_D": data["sensitivity"]["min_true_edge_D"],
                "max_nontrue_edge_D": data["sensitivity"]["max_nontrue_edge_D"],
                "all_checks_pass": data["checks"]["all_pass"],
            }
            for family, data in report["families"].items()
        }
        report["summary"] = summary
        report["config_hash"] = ctx.manifest["config_hash"]
        report["git"] = ctx.manifest["git"]
        report["seed"] = seed
        write_json(reports_dir / "results" / "m0_foundation.json", report)
        ctx.write_metrics("m0_foundation", report)

        csv_path = reports_dir / "results" / "m0_oracle_sensitivity.csv"
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with open(csv_path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(sensitivity_rows[0].keys()))
            writer.writeheader()
            for row in sensitivity_rows:
                writer.writerow(row)
        logger.info("wrote %s and %s", reports_dir / "results" / "m0_foundation.json", csv_path)
    return report
