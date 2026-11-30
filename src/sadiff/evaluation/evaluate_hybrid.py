"""Unified M3.5 evaluation: adapter + one-call evaluation of any ScoreModel.

All models are evaluated with the **frozen M3** functions (fixed inputs, informative
mask, active targets, per-level/band aggregation) so no fusion method gets a
different Jacobian definition or aggregation.
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import Tensor

from ..data.oracle import Oracle
from ..data.splits import SplitData
from ..models.base import ScoreModel
from ..models.schedule import VPSchedule
from .evaluate import compute_informative_levels, evaluate_jacobians


class ScoreModelProvider:
    """Adapt a ``ScoreModel`` (``score_and_jacobian(u,c,target,sigma)``) to the M3 provider API."""

    def __init__(self, model: ScoreModel):
        self.model = model

    def __call__(self, u: Tensor, c: Tensor, target: Tensor, alpha, sigma) -> Tuple[Tensor, Tensor]:
        return self.model.score_and_jacobian(u, c, target, sigma)


def score_gap(
    model: ScoreModel,
    reference: ScoreModel,
    splits: SplitData,
    cfg: Mapping[str, Any],
    split: str = "test",
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
    allow_test: bool = True,
) -> Dict[str, Any]:
    """Diagnostic: RMSE between the student and reference (teacher) score on fixed inputs.

    Used to check whether a distilled student merely copies the teacher (M3.5 Q3).
    This is an evaluation-time diagnostic and never used for training or selection.
    """
    from .evaluate import fixed_conditions
    from ..models.schedule import VPSchedule

    eval_cfg = cfg.get("m35", {}).get("eval", {})
    n = int(eval_cfg.get("n_gap_samples", 256))
    levels = list(cfg["eval"]["report_levels"])[:3]
    eval_seed = int(cfg["eval"]["seed"])
    prov_device = device or torch.device("cpu")
    schedule = VPSchedule.from_config(cfg)
    a_grid, s_grid = schedule.grid(torch.device("cpu"), torch.float64)
    rmses, nrmse_relative = [], []
    for target in range(int(cfg["data"]["n_nodes"])):
        cond_np, y_np = fixed_conditions(splits, split, target, n, eval_seed, allow_test=allow_test)
        c = torch.tensor(cond_np, dtype=dtype, device=prov_device)
        y = torch.tensor(y_np, dtype=dtype, device=prov_device)
        t = torch.full((n,), target, dtype=torch.long, device=prov_device)
        for level in levels:
            alpha = float(a_grid[level])
            sigma = float(s_grid[level])
            eps = torch.tensor(np.random.default_rng(eval_seed + 31 * target + level).standard_normal(n),
                               dtype=dtype, device=prov_device)
            u = alpha * y + sigma * eps
            s_model = model.score(u, c, t, sigma).detach().cpu().numpy()
            s_ref = reference.score(u, c, t, sigma).detach().cpu().numpy()
            rmse = float(np.sqrt(np.mean((s_model - s_ref) ** 2)))
            scale = float(np.sqrt(np.mean(s_ref ** 2))) + 1e-12
            rmses.append(rmse)
            nrmse_relative.append(rmse / scale)
    return {
        "split": split,
        "n_conditions_per_target": n,
        "levels": levels,
        "score_rmse_vs_reference": float(np.mean(rmses)) if rmses else float("nan"),
        "score_nrmse_vs_reference": float(np.mean(nrmse_relative)) if nrmse_relative else float("nan"),
    }


def evaluate_model(
    model: ScoreModel,
    oracle: Oracle,
    splits: SplitData,
    schedule: VPSchedule,
    cfg: Mapping[str, Any],
    split: str = "val",
    informative_mask: Optional[Sequence[int]] = None,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
    allow_test: bool = False,
    include_distribution: bool = False,
    include_regions: bool = False,
    include_score: bool = True,
    reference_model: Optional[ScoreModel] = None,
) -> Dict[str, Any]:
    """Evaluate score/Jacobian (and optionally distribution/region metrics) on one split.

    Test reads require ``split="test"`` **and** ``allow_test=True`` explicitly (Test Guard).
    ``reference_model`` adds a student-vs-teacher score gap diagnostic (evaluation only).
    """
    provider = ScoreModelProvider(model)
    if informative_mask is None:
        informative_mask = compute_informative_levels(oracle, splits, schedule, cfg)["mask"]
    evaluation = evaluate_jacobians(
        provider, oracle, splits, schedule, cfg, split,
        informative_mask=informative_mask,
        provider_device=device, provider_dtype=dtype,
        allow_test=allow_test,
    )
    result: Dict[str, Any] = {"jacobian": evaluation, "skip": {}}
    if include_distribution:
        from .evaluate_distribution import distribution_metrics
        result["distribution"] = distribution_metrics(
            model, oracle, splits, cfg, split, device=device, dtype=dtype, allow_test=allow_test
        )
    if include_regions:
        from .evaluate_distribution import region_metrics
        result["regions"] = region_metrics(
            model, oracle, splits, cfg, split, device=device, dtype=dtype, allow_test=allow_test
        )
    if reference_model is not None:
        result["score_gap"] = score_gap(
            model, reference_model, splits, cfg, split, device=device, dtype=dtype, allow_test=allow_test
        )
    return result
