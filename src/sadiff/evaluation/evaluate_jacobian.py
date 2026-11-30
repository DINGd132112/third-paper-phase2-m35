"""Jacobian-accuracy helpers for M3.5 (frozen M3 definitions; identical for all models)."""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Sequence

from ..data.oracle import Oracle
from ..data.splits import SplitData
from ..models.base import ScoreModel
from ..models.schedule import VPSchedule
from .evaluate import evaluate_jacobians
from .evaluate_hybrid import ScoreModelProvider


def evaluate_jacobian(
    model: ScoreModel,
    oracle: Oracle,
    splits: SplitData,
    schedule: VPSchedule,
    cfg: Mapping[str, Any],
    split: str = "test",
    informative_mask: Optional[Sequence[int]] = None,
    device=None,
    dtype=None,
    allow_test: bool = True,
) -> Dict[str, Any]:
    """Full frozen-M3 Jacobian evaluation (per level / band / overall + dependency AUROC)."""
    provider = ScoreModelProvider(model)
    return evaluate_jacobians(
        provider, oracle, splits, schedule, cfg, split,
        informative_mask=informative_mask, provider_device=device, provider_dtype=dtype,
        allow_test=allow_test,
    )
