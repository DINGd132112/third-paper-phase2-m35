"""Score-accuracy helpers for M3.5 (thin wrapper over the frozen M3 evaluation)."""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Sequence

from ..data.oracle import Oracle
from ..data.splits import SplitData
from ..models.base import ScoreModel
from ..models.schedule import VPSchedule
from .evaluate import evaluate_jacobians
from .evaluate_hybrid import ScoreModelProvider


def evaluate_score(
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
    """Return only the score-related metrics (RMSE / Pearson, per level / band / overall)."""
    provider = ScoreModelProvider(model)
    evaluation = evaluate_jacobians(
        provider, oracle, splits, schedule, cfg, split,
        informative_mask=informative_mask, provider_device=device, provider_dtype=dtype,
        allow_test=allow_test,
    )
    per_level = [{"level": row["level"], "score_rmse": row["score_rmse"],
                  "score_pearson": row["score_pearson"]} for row in evaluation["per_level"]]
    return {
        "split": split,
        "per_level": per_level,
        "per_band": {name: {"score_rmse": values["score_rmse"],
                            "score_pearson": values["score_pearson"]}
                     for name, values in evaluation["per_band"].items()},
        "overall": {"score_rmse": evaluation["overall"]["score_rmse"],
                    "score_pearson": evaluation["overall"]["score_pearson"]},
    }
