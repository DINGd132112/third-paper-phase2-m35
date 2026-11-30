"""Method H trainers: MDN-initialized diffusion (C2).

The diffusion condition encoder shares shapes with the MDN trunk's first two linear
layers; only those compatible parameters are transferred (``transfer_mdn_encoder``).
The rest of the diffusion network keeps standard initialisation. C2 ablations:
random init (``transfer=False``), init-only evaluation (no training), and frozen
transferred encoder (``freeze_encoder=True``).
"""

from __future__ import annotations

from typing import Any, Mapping, Optional

import torch

from ..data.splits import SplitData
from ..models.mdn import MDN
from ..models.mdn_diffusion_init import EncoderConditionedScoreNet, transfer_mdn_encoder
from .diffusion import DiffusionTrainer


class MDNInitTrainer(DiffusionTrainer):
    """Train the encoder-conditioned diffusion after MDN encoder initialisation."""

    def __init__(
        self,
        cfg: Mapping[str, Any],
        splits: SplitData,
        seed: int,
        device,
        dtype,
        logger=None,
        mdn: Optional[MDN] = None,
        transfer: bool = True,
        freeze_encoder: bool = False,
        hidden=None,
    ):
        if mdn is None:
            raise ValueError("MDNInitTrainer requires a trained MDN")
        cond_hidden = int(mdn.trunk[0].out_features)
        model = EncoderConditionedScoreNet.from_config(cfg, hidden=hidden, cond_hidden=cond_hidden)
        self.transfer_report = transfer_mdn_encoder(mdn, model) if transfer else {
            "transferred": [], "num_transferred": 0,
            "num_total": int(sum(p.numel() for p in model.parameters())),
            "ratio": 0.0, "skipped": [],
        }
        if freeze_encoder:
            model.freeze_cond_encoder(True)
        super().__init__(cfg, splits, seed, device, dtype, logger=logger, model=model)
        self.encoder_model = model
        self.freeze_encoder = bool(freeze_encoder)


def build_init_model(cfg: Mapping[str, Any], mdn: MDN, transfer: bool = True,
                     freeze_encoder: bool = False, hidden=None) -> tuple[EncoderConditionedScoreNet, dict]:
    """Build the C2 model without a trainer (C2-1: init-only evaluation)."""
    cond_hidden = int(mdn.trunk[0].out_features)
    model = EncoderConditionedScoreNet.from_config(cfg, hidden=hidden, cond_hidden=cond_hidden)
    report = transfer_mdn_encoder(mdn, model) if transfer else {
        "transferred": [], "num_transferred": 0,
        "num_total": int(sum(p.numel() for p in model.parameters())),
        "ratio": 0.0, "skipped": [],
    }
    if freeze_encoder:
        model.freeze_cond_encoder(True)
    model.eval()
    return model, report
