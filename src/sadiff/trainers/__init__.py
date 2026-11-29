"""Trainers sub-package: MDN teacher (M1), VP diffusion (M2/M3)."""

from __future__ import annotations

from .teacher import TeacherTrainer, TeacherTrainResult

__all__ = ["TeacherTrainer", "TeacherTrainResult"]
