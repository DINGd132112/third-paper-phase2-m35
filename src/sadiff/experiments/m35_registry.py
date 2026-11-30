"""M3.5 registry helpers: method lookup (configs) + parameter-matching control."""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch

from ..models.mdn_conditioned_diffusion import MDNConditionedScoreNet
from ..models.score_net import ScoreNet
from .m35_configs import (
    ABLATION_METHODS,
    ALL_METHODS,
    MAIN_METHODS,
    MethodSpec,
    get_method,
    method_config,
    methods_for_stage,
)


def count_parameters(module: torch.nn.Module) -> int:
    return int(sum(p.numel() for p in module.parameters()))


def count_trainable(module: torch.nn.Module) -> int:
    return int(sum(p.numel() for p in module.parameters() if p.requires_grad))


def param_matched_hidden_width(
    cfg: Mapping[str, Any],
    target_trainable: int,
    mdn,
    widths: Optional[Sequence[int]] = None,
) -> Tuple[int, int, List[Dict[str, int]]]:
    """Choose a standard-diffusion hidden width whose trainable count best matches ``target_trainable``.

    Reference target: method F's trainable diffusion parameters (frozen MDN excluded), i.e. the
    capacity added by the fusion input. Returns ``(width, params, table)``.
    """
    m35 = cfg.get("m35", {})
    default_widths = [64, 96, 112, 124, 128, 132, 136, 140, 144, 148, 152, 160, 176, 192, 208, 224, 256, 320]
    widths = widths or m35.get("wide", {}).get("widths", default_widths)
    candidates = [int(w) for w in widths]
    candidates = sorted(set(candidates + default_widths))
    if int(target_trainable) < 5000:
        # smoke/small-budget runs need a finer low-width grid to match the parameter target
        candidates = sorted(set(candidates + list(range(16, 65, 2))))
    table: List[Dict[str, int]] = []
    best_width, best_params, best_gap = int(candidates[0]), 0, None
    for width in candidates:
        temp = ScoreNet(
            n_nodes=int(cfg["data"]["n_nodes"]),
            hidden=(int(width), int(width)),
            sigma_features=int(cfg["diffusion"]["sigma_features"]),
            node_embedding=int(cfg["diffusion"]["node_embedding"]),
            activation=str(cfg["diffusion"].get("activation", "silu")),
        )
        params = count_trainable(temp)
        table.append({"width": int(width), "trainable_params": params})
        gap = abs(params - int(target_trainable))
        if best_gap is None or gap < best_gap:
            best_width, best_params, best_gap = int(width), params, gap
    return best_width, best_params, table


def f_trainable_parameter_target(cfg: Mapping[str, Any], mdn) -> int:
    """Trainable diffusion parameters of method F (MDN frozen, excluded)."""
    model = MDNConditionedScoreNet.from_config(cfg, mdn, use_original_condition=True)
    return count_trainable(model)


__all__ = [
    "MethodSpec",
    "MAIN_METHODS",
    "ABLATION_METHODS",
    "ALL_METHODS",
    "get_method",
    "methods_for_stage",
    "method_config",
    "count_parameters",
    "count_trainable",
    "param_matched_hidden_width",
    "f_trainable_parameter_target",
]
