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


def evaluate_model(
    model: ScoreModel,
    oracle: Oracle,
    splits: SplitData,
    schedule: VPSchedule,
    cfg: Mapping[str, Any],
    split: str = "test",
    informative_mask: Optional[Sequence[int]] = None,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
    allow_test: bool = True,
    include_distribution: bool = False,
    include_regions: bool = False,
    include_score: bool = True,
) -> Dict[str, Any]:
    """Evaluate score/Jacobian (and optionally distribution/region metrics) on one split."""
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
    return result
