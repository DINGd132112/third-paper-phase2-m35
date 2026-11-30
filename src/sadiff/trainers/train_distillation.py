"""Method G trainers: MDN score distillation (C1).

``L = L_DSM + beta * E ||s_student - s_teacher||^2`` where the teacher is the frozen
data-driven MDN noisy score at the same ``(u, c, sigma)``.
"""

from __future__ import annotations

from typing import Any, Mapping, Optional

from ..data.splits import SplitData
from ..models.mdn import MDN
from ..models.mdn_score_distillation import MDNScoreTeacher
from ..models.score_net import ScoreNet
from .diffusion import DiffusionTrainer


class DistillationTrainer(DiffusionTrainer):
    """DSM + MDN score distillation student trainer."""

    def __init__(
        self,
        cfg: Mapping[str, Any],
        splits: SplitData,
        seed: int,
        device,
        dtype,
        logger=None,
        teacher_mdn: Optional[MDN] = None,
        beta: float = 1.0,
        student_model: Optional[ScoreNet] = None,
    ):
        if teacher_mdn is None:
            raise ValueError("DistillationTrainer requires a trained MDN teacher")
        teacher = MDNScoreTeacher(teacher_mdn)
        student = student_model if student_model is not None else ScoreNet.from_config(cfg)
        super().__init__(
            cfg, splits, seed, device, dtype, logger=logger, model=student,
            distill_teacher=teacher.score, distill_beta=float(beta),
        )
        self.teacher = teacher
        self.beta = float(beta)
        self.student = student
