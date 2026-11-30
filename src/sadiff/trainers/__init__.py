"""Trainers sub-package: M1-M3 baselines + M3.5 fusion trainers."""

from __future__ import annotations

from .diffusion import DiffusionTrainResult, DiffusionTrainer
from .teacher import TeacherTrainer, TeacherTrainResult
from .train_anchor_residual import AnchorResidualTrainer, JointFineTuneResult, joint_finetune
from .train_conditioned_diffusion import ConditionedDiffusionTrainer
from .train_distillation import DistillationTrainer
from .train_mdn_initialized import MDNInitTrainer, build_init_model

__all__ = [
    "TeacherTrainer",
    "TeacherTrainResult",
    "DiffusionTrainer",
    "DiffusionTrainResult",
    "AnchorResidualTrainer",
    "JointFineTuneResult",
    "joint_finetune",
    "ConditionedDiffusionTrainer",
    "DistillationTrainer",
    "MDNInitTrainer",
    "build_init_model",
]
