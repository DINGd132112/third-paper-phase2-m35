"""Distribution metrics for M3.5 (CRPS / PICP / PIT / conditional moments).

- Analytic mixture arms (``NoisyMDNScore``): exact mixture NLL, closed-form CRPS,
  PIT KS statistic.
- Score-model arms (diffusion / hybrid / distillation / init): CRPS and PICP@90
  estimated from probability-flow ODE samples (``models`` score only; **no NLL**,
  consistent with the M0-M3 exclusion of Probability-Flow NLL).
"""

from __future__ import annotations

import math
from typing import Any, Dict, Mapping, Optional, Tuple

import numpy as np
import torch
from torch import Tensor

from ..data.oracle import Oracle
from ..data.splits import SplitData
from ..models.base import ScoreModel, alpha_of_sigma, sigma_vector
from ..models.mdn import MDN
from ..models.noisy_mdn_score import NoisyMDNScore
from .evaluate import fixed_conditions

SQRT1_2 = 1.0 / math.sqrt(2.0)
SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)


# ---------------------------------------------------------------------------
# closed-form mixture quantities
# ---------------------------------------------------------------------------
def _normal_cdf(x: Tensor) -> Tensor:
    return 0.5 * (1.0 + torch.erf(x * SQRT1_2))


def _normal_pdf(x: Tensor) -> Tensor:
    return torch.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def mixture_crps(log_pi: Tensor, mu: Tensor, log_scale: Tensor, y: Tensor) -> Tensor:
    """Per-sample CRPS of a Gaussian mixture (closed form; scaled mixture)."""
    pi = torch.exp(log_pi)
    scale = torch.exp(log_scale)
    diff = mu - y.view(-1, 1)
    z = diff / scale
    first = (diff * (2.0 * _normal_cdf(z) - 1.0) + 2.0 * scale * _normal_pdf(z))
    term1 = (pi * first).sum(dim=-1)
    # E|X - X'| = sum_{k,l} pi_k pi_l E|N(mu_k - mu_l, s_kl^2)|
    m = mu.unsqueeze(2) - mu.unsqueeze(1)                             # (B,K,K) mu_k - mu_l
    s2 = scale.unsqueeze(2) ** 2 + scale.unsqueeze(1) ** 2            # (B,K,K)
    s = torch.sqrt(s2)
    w = pi.unsqueeze(2) * pi.unsqueeze(1)                             # pi_k pi_l
    expectation = s * SQRT_2_OVER_PI * torch.exp(-0.5 * m * m / s2) + m * (2.0 * _normal_cdf(m / s) - 1.0)
    term2 = (w * expectation).sum(dim=(-1, -2))
    return term1 - 0.5 * term2


def mixture_nll(log_pi: Tensor, mu: Tensor, log_scale: Tensor, y: Tensor) -> Tensor:
    d = y.view(-1, 1) - mu
    log_n = -0.5 * (d * d / torch.exp(2.0 * log_scale) + 2.0 * log_scale + math.log(2.0 * math.pi))
    return -torch.logsumexp(log_pi + log_n, dim=-1)


def mixture_cdf(log_pi: Tensor, mu: Tensor, log_scale: Tensor, y: Tensor) -> Tensor:
    scale = torch.exp(log_scale)
    z = (y.view(-1, 1) - mu) / scale
    return (torch.exp(log_pi) * _normal_cdf(z)).sum(dim=-1)


# ---------------------------------------------------------------------------
# probability-flow ODE sampling (only for distribution metrics)
# ---------------------------------------------------------------------------
@torch.no_grad()
def sample_pf_ode(
    model: ScoreModel,
    c: Tensor,
    target: Tensor,
    n_samples: int,
    cfg: Mapping[str, Any],
    device: torch.device,
    dtype: torch.dtype,
    generator: Optional[torch.Generator] = None,
) -> Tensor:
    """Sample ``(B, n_samples)`` from ``p(y | c)`` via the VP probability-flow ODE.

    Euler integration of ``dy/dsigma = -sigma / alpha(sigma)^2 * (y + s(y, sigma, c))``
    from ``sigma_start`` down to ``sigma_min``; ``alpha^2 + sigma^2 = 1``.
    """
    eval_cfg = cfg.get("m35", {}).get("eval", {})
    steps = int(eval_cfg.get("pf_steps", 120))
    sigma_start = float(eval_cfg.get("sigma_start", 0.995))
    sigma_min = float(eval_cfg.get("sigma_min", 1e-3))
    gen = generator or torch.Generator(device=device)
    batch = c.shape[0]
    c_rep = c.repeat_interleave(n_samples, dim=0).to(dtype=dtype, device=device)
    t_rep = target.repeat_interleave(n_samples).to(device=device)
    y = torch.randn(batch * n_samples, generator=gen, device=device, dtype=dtype)
    sigmas = torch.logspace(math.log10(sigma_start), math.log10(sigma_min), steps + 1,
                            dtype=torch.float64).to(device=device, dtype=dtype)
    for index in range(steps):
        sigma = sigmas[index].expand(batch * n_samples)
        sigma_next = sigmas[index + 1]
        alpha = alpha_of_sigma(sigma)
        s = model.score(y, c_rep, t_rep, sigma)
        dy = -sigma / torch.clamp(alpha ** 2, min=1e-6) * (y + s)
        y = y + (sigma_next - sigmas[index]) * dy
    return y.view(batch, n_samples)


def _efficiency_chunks(cfg: Mapping[str, Any]) -> int:
    return 4


def _crps_from_samples(samples: Tensor, y: Tensor) -> float:
    """CRPS estimator from ``m`` samples per condition (samples: (B,m), y: (B,))."""
    m = samples.shape[1]
    s_sorted, _ = torch.sort(samples, dim=1)
    term1 = (samples - y.view(-1, 1)).abs().mean(dim=1)
    # sum_{i,j}|x_i-x_j| = 2 * sum_i (2i - m - 1) x_(i)   (sorted ascending, 0-based i)
    idx = torch.arange(1, m + 1, device=samples.device, dtype=samples.dtype)
    rank_coef = (2.0 * idx - m - 1.0)
    pairwise = (2.0 * (s_sorted * rank_coef).sum(dim=1) / (m * m)) / 2.0
    return float((term1 - pairwise).mean())


# ---------------------------------------------------------------------------
# distribution metrics
# ---------------------------------------------------------------------------
def distribution_metrics(
    model: ScoreModel,
    oracle: Oracle,
    splits: SplitData,
    cfg: Mapping[str, Any],
    split: str = "val",
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
    allow_test: bool = False,
) -> Dict[str, Any]:
    """Distribution metrics with a **common** PF-sampled estimator across all arms.

    - ``crps`` / ``picp90``: PF-ODE sampled estimates (identical estimator for every
      model type, so cross-arm comparisons are apples-to-apples; finite-sample bias is
      documented in the reports).
    - ``crps_closed`` / ``picp90_closed`` / ``nll`` / ``pit_ks``: analytic diagnostics
      for the MDN arms only (exact formulas).
    - ``anchor_nll``: diagnostic NLL of the frozen MDN anchor for hybrid models (E/A2).
    """
    eval_cfg = cfg.get("m35", {}).get("eval", {})
    n_conditions = int(eval_cfg.get("n_dist_samples", 128))
    n_samples = int(eval_cfg.get("n_pf_samples", 64))
    eval_seed = int(cfg["eval"]["seed"])
    prov_device = device or torch.device("cpu")
    is_analytic = isinstance(model, NoisyMDNScore)
    anchor_mdn = None
    if is_analytic:
        anchor_mdn = model.mdn
    else:
        candidate = getattr(model, "anchor", None)
        if isinstance(candidate, MDN):
            anchor_mdn = candidate

    nll_values: list[float] = []
    crps_closed_values: list[float] = []
    picp_closed_values: list[float] = []
    pit_ks_values: list[float] = []
    anchor_nll_values: list[float] = []
    crps_sampled_values: list[float] = []
    picp_sampled_values: list[float] = []
    gen = torch.Generator(device=prov_device)
    gen.manual_seed(eval_seed + 4242)
    for target in range(oracle.n_nodes):
        cond_np, y_np = fixed_conditions(splits, split, target, n_conditions, eval_seed, allow_test=allow_test)
        c = torch.tensor(cond_np, dtype=dtype, device=prov_device)
        y = torch.tensor(y_np, dtype=dtype, device=prov_device)
        t = torch.full((n_conditions,), target, dtype=torch.long, device=prov_device)
        if is_analytic:
            log_pi, mu, log_scale = anchor_mdn(c, t)
            nll_values.append(float(mixture_nll(log_pi, mu, log_scale, y).mean()))
            crps_closed_values.append(float(mixture_crps(log_pi, mu, log_scale, y).mean()))
            cdf = mixture_cdf(log_pi, mu, log_scale, y)
            picp_closed_values.append(float(((cdf > 0.05) & (cdf < 0.95)).double().mean()))
            pit = cdf.detach().cpu().numpy()
            pit.sort()
            grid = (np.arange(1, pit.size + 1) - 0.5) / pit.size
            pit_ks_values.append(float(np.max(np.abs(pit - grid))))
        if anchor_mdn is not None and not is_analytic:
            log_pi, mu, log_scale = anchor_mdn(c, t)
            anchor_nll_values.append(float(mixture_nll(log_pi, mu, log_scale, y).mean()))
        # common sampled estimator (all arms, including analytic MDN arms)
        samples = sample_pf_ode(model, c, t, n_samples, cfg, prov_device, dtype, generator=gen)
        crps_sampled_values.append(_crps_from_samples(samples, y))
        q05 = torch.quantile(samples, 0.05, dim=1)
        q95 = torch.quantile(samples, 0.95, dim=1)
        picp_sampled_values.append(float(((y >= q05) & (y <= q95)).double().mean()))
    return {
        "kind": "analytic_mdn" if is_analytic else "pf_ode_sampling",
        "split": split,
        "n_conditions_per_target": n_conditions,
        "crps": float(np.mean(crps_sampled_values)) if crps_sampled_values else float("nan"),
        "crps_sampled": float(np.mean(crps_sampled_values)) if crps_sampled_values else float("nan"),
        "crps_closed": float(np.mean(crps_closed_values)) if crps_closed_values else float("nan"),
        "nll": float(np.mean(nll_values)) if nll_values else float("nan"),
        "anchor_nll": float(np.mean(anchor_nll_values)) if anchor_nll_values else float("nan"),
        "picp90": float(np.mean(picp_sampled_values)) if picp_sampled_values else float("nan"),
        "picp90_sampled": float(np.mean(picp_sampled_values)) if picp_sampled_values else float("nan"),
        "picp90_closed": float(np.mean(picp_closed_values)) if picp_closed_values else float("nan"),
        "pit_ks": float(np.mean(pit_ks_values)) if pit_ks_values else float("nan"),
        "pf_samples": n_samples,
        "estimator_note": "crps/picp90 are common PF-ODE sampled estimates; closed/analytic only for MDN arms",
    }


# ---------------------------------------------------------------------------
# region analysis (mixture DGP only)
# ---------------------------------------------------------------------------
def region_metrics(
    model: ScoreModel,
    oracle: Oracle,
    splits: SplitData,
    cfg: Mapping[str, Any],
    split: str = "val",
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
    allow_test: bool = False,
) -> Dict[str, Any]:
    """Score/Jacobian metrics in Peak / Interpeak-overlap / Low-density regions (mixture only)."""
    if getattr(oracle, "family", "") != "mixture":
        return {"applicable": False}
    eval_cfg = cfg.get("m35", {}).get("eval", {})
    n = int(eval_cfg.get("n_region_samples", 512))
    eval_seed = int(cfg["eval"]["seed"])
    levels = list(cfg["eval"]["report_levels"])
    prov_device = device or torch.device("cpu")
    alphas, sigmas = [], []
    from ..models.schedule import VPSchedule
    schedule = VPSchedule.from_config(cfg)
    a_grid, s_grid = schedule.grid(torch.device("cpu"), torch.float64)
    accum: Dict[str, Dict[str, list]] = {
        "peak": {"score_rmse": [], "jac_pearson": [], "jac_nrmse": []},
        "interpeak": {"score_rmse": [], "jac_pearson": [], "jac_nrmse": []},
        "low_density": {"score_rmse": [], "jac_pearson": [], "jac_nrmse": []},
    }
    for target in range(oracle.n_nodes):
        cond_np, y_np = fixed_conditions(splits, split, target, n, eval_seed, allow_test=allow_test)
        c = torch.tensor(cond_np, dtype=dtype, device=prov_device)
        y = torch.tensor(y_np, dtype=dtype, device=prov_device)
        t = torch.full((n,), target, dtype=torch.long, device=prov_device)
        params = oracle.params_std(target, c.to(oracle.device, oracle.dtype))
        pi = params["pi"][:, 0].detach().cpu().numpy()          # responsibility of component 1
        logp = oracle.conditional_log_prob(
            target,
            y.detach().to(device=oracle.device, dtype=oracle.dtype),
            c.detach().to(device=oracle.device, dtype=oracle.dtype),
        ).detach().cpu().numpy()
        low_cut = float(np.quantile(logp, 0.10))
        masks = {
            "peak": np.abs(pi - 0.5) > 0.35,
            "interpeak": np.abs(pi - 0.5) <= 0.10,
            "low_density": logp < low_cut,
        }
        cross = [j for j in range(oracle.n_nodes) if j != target]
        for level in levels:
            alpha = float(a_grid[level])
            sigma = float(s_grid[level])
            eps = torch.tensor(np.random.default_rng(eval_seed + 7 * target + level).standard_normal(n),
                               dtype=dtype, device=prov_device)
            u = alpha * y + sigma * eps
            s_pred, jac_pred = model.score_and_jacobian(u, c, t, sigma)
            s_star, jac_star = oracle.noised_score_and_jacobian(
                target, u.detach().cpu().to(oracle.dtype), c.detach().cpu().to(oracle.dtype),
                alpha, sigma,
            )
            s_pred_np = s_pred.detach().cpu().numpy()
            s_star_np = s_star.detach().cpu().numpy()
            jac_pred_np = jac_pred.detach().cpu().numpy()
            jac_star_np = jac_star.detach().cpu().numpy()
            for name, mask in masks.items():
                if mask.sum() < 16:
                    continue
                accum[name]["score_rmse"].append(float(np.sqrt(np.mean((s_pred_np[mask] - s_star_np[mask]) ** 2))))
                accum[name]["jac_pearson"].append(_pearson_np(jac_pred_np[mask][:, cross], jac_star_np[mask][:, cross]))
                accum[name]["jac_nrmse"].append(_nrmse_np(jac_pred_np[mask][:, cross], jac_star_np[mask][:, cross]))
    result = {"applicable": True, "n_samples": n, "levels": levels, "regions": {}}
    for name, values in accum.items():
        result["regions"][name] = {key: float(np.mean(val)) if val else float("nan")
                                   for key, val in values.items()}
    return result


def _pearson_np(a: np.ndarray, b: np.ndarray) -> float:
    from .metrics import pearson
    return pearson(a, b)


def _nrmse_np(a: np.ndarray, b: np.ndarray) -> float:
    from .metrics import normalized_rmse
    return normalized_rmse(a, b)
