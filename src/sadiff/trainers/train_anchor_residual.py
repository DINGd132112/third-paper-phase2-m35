"""Method E trainers: residual diffusion on a frozen MDN anchor, plus A2 joint fine-tuning.

Training objective (main, M3.5 MATH §3.1)::

    r* = -eps/sigma - s_{MDN,sigma}(u; c)
    L_res = E || r_theta(u,c,sigma) - r* ||^2

``A2`` (ablation) starts from the A1 model and jointly fine-tunes anchor + residual
with the DSM loss on the full hybrid score for ``joint_finetune_steps`` updates.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional

import numpy as np
import torch
from torch import Tensor

from ..data.splits import SplitData
from ..losses.hybrid_objective import hybrid_dsm_loss
from ..losses.residual_dsm import residual_dsm_loss
from ..models.hybrid_anchor_residual import HybridAnchorResidual
from ..models.mdn import MDN
from ..models.score_net import ScoreNet
from ..models.schedule import VPSchedule
from .diffusion import DiffusionTrainResult, DiffusionTrainer


class AnchorResidualTrainer(DiffusionTrainer):
    """Train the residual score network on Train with the MDN anchor frozen; select on Val."""

    def __init__(
        self,
        cfg: Mapping[str, Any],
        splits: SplitData,
        seed: int,
        device: torch.device,
        dtype: torch.dtype,
        logger=None,
        anchor_mdn: Optional[MDN] = None,
        residual_model: Optional[ScoreNet] = None,
    ):
        if anchor_mdn is None:
            raise ValueError("AnchorResidualTrainer requires a trained MDN anchor")
        residual = residual_model if residual_model is not None else ScoreNet.from_config(cfg)
        hybrid = HybridAnchorResidual(anchor=anchor_mdn, residual=residual, freeze_anchor=True)
        super().__init__(cfg, splits, seed, device, dtype, logger=logger, model=hybrid)
        self.hybrid = hybrid

    def _loss_parts(self, batch: Dict[str, Tensor], create_graph: bool) -> Dict[str, Tensor]:
        c, target = batch["c"], batch["target"]
        u, sigma, eps = batch["u"], batch["sigma"], batch["eps"]
        s_anchor = self.hybrid.anchor_score(u, c, target, sigma)
        r_pred = self.hybrid.residual_score(u, c, target, sigma)
        loss = residual_dsm_loss(r_pred, eps, sigma, s_anchor)
        return {"dsm": loss, "residual": loss, "total": loss}


@dataclass
class JointFineTuneResult:
    model: HybridAnchorResidual
    best_val: float
    best_step: int
    history: List[Dict[str, float]]
    anchor_before: Dict[str, Tensor]


def joint_finetune(
    model: HybridAnchorResidual,
    cfg: Mapping[str, Any],
    splits: SplitData,
    seed: int,
    device: torch.device,
    dtype: torch.dtype,
    logger=None,
    steps: Optional[int] = None,
    residual_lr: Optional[float] = None,
    anchor_lr: Optional[float] = None,
) -> JointFineTuneResult:
    """A2: joint fine-tuning of MDN anchor + residual on the hybrid DSM objective."""
    m35 = cfg.get("m35", {})
    anchor_cfg = m35.get("anchor", {})
    steps = int(steps if steps is not None else anchor_cfg.get("joint_finetune_steps", 500))
    residual_lr = float(residual_lr if residual_lr is not None else cfg["diffusion"]["lr"])
    anchor_lr = float(anchor_lr if anchor_lr is not None else anchor_cfg.get("joint_lr_mdn", 1e-4))

    helper = DiffusionTrainer(cfg, splits, seed, device, dtype, logger=logger, model=model)
    model.unfreeze_anchor()
    model.train()
    optimizer = torch.optim.AdamW(model.param_groups(residual_lr=residual_lr, anchor_lr=anchor_lr),
                                  weight_decay=float(cfg["diffusion"]["weight_decay"]))
    val_batches = helper.val_batches
    anchor_before = {name: value.detach().cpu().clone()
                     for name, value in model.anchor.state_dict().items()}
    eval_every = int(cfg["diffusion"].get("eval_every", 100))
    best_val, best_step, best_state = float("inf"), -1, None
    history: List[Dict[str, float]] = []

    def _val() -> float:
        model.eval()
        losses = []
        with torch.no_grad():
            for batch in val_batches:
                s = model.score(batch["u"], batch["c"], batch["target"], batch["sigma"])
                losses.append(float(hybrid_dsm_loss(s, batch["eps"], batch["sigma"])))
        model.train()
        return float(np.mean(losses))

    for step in range(1, steps + 1):
        batch = helper._sample_train_batch()
        s_hybrid = model.score(batch["u"], batch["c"], batch["target"], batch["sigma"])
        loss = hybrid_dsm_loss(s_hybrid, batch["eps"], batch["sigma"])
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],
                                       float(cfg["diffusion"].get("grad_clip", 5.0)))
        optimizer.step()
        if step % eval_every == 0 or step == steps:
            value = _val()
            history.append({"step": float(step), "train_hybrid_dsm": float(loss), "val_hybrid_dsm": value})
            if logger is not None:
                logger.info("[A2 joint s%d] step %d/%d val_hybrid_dsm=%.5f", seed, step, steps, value)
            if value < best_val:
                best_val, best_step = value, step
                best_state = {name: value.detach().cpu().clone()
                              for name, value in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return JointFineTuneResult(model=model, best_val=best_val, best_step=best_step,
                               history=history, anchor_before=anchor_before)
