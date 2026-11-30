"""Method F trainers: MDN-conditioned diffusion (frozen MDN / end-to-end ablation).

The MDN features ``phi_MDN(c)`` are part of the score network input (see
``models/mdn_conditioned_diffusion.py``). Main F freezes MDN parameters but keeps
the computation graph from ``phi`` to ``c``. B2 unfreezes the MDN for end-to-end
training with a smaller learning rate; B3 removes the raw condition input.
"""

from __future__ import annotations

from typing import Any, Mapping, Optional

import torch

from ..data.splits import SplitData
from ..models.mdn import MDN
from ..models.mdn_conditioned_diffusion import MDNConditionedScoreNet
from .diffusion import DiffusionTrainer


class ConditionedDiffusionTrainer(DiffusionTrainer):
    """Train a diffusion score net conditioned on frozen MDN distribution features."""

    def __init__(
        self,
        cfg: Mapping[str, Any],
        splits: SplitData,
        seed: int,
        device: torch.device,
        dtype: torch.dtype,
        logger=None,
        mdn: Optional[MDN] = None,
        use_original_condition: bool = True,
        end_to_end: bool = False,
        hidden=None,
    ):
        if mdn is None:
            raise ValueError("ConditionedDiffusionTrainer requires a trained MDN")
        model = MDNConditionedScoreNet.from_config(
            cfg, mdn, use_original_condition=use_original_condition, hidden=hidden
        )
        param_groups = None
        if end_to_end:
            model.unfreeze_mdn()
            diffusion_lr = float(cfg["diffusion"]["lr"])
            mdn_lr = float(cfg.get("m35", {}).get("conditioned", {}).get("end_to_end_lr_mdn", 1e-4))
            param_groups = model.param_groups(diffusion_lr=diffusion_lr, mdn_lr=mdn_lr)
        super().__init__(cfg, splits, seed, device, dtype, logger=logger,
                         model=model, param_groups=param_groups)
        self.conditioned = model
