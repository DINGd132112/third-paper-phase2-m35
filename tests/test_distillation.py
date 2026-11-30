"""M3.5 tests: MDN score distillation (method G) alignment, stop-grad, trainer."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from sadiff.losses.distillation import distillation_loss, dsm_plus_distillation
from sadiff.models.mdn_score_distillation import MDNScoreTeacher
from sadiff.models.noisy_mdn_score import noisy_mdn_score
from sadiff.trainers import DistillationTrainer

torch.set_default_dtype(torch.float64)


def test_distillation_loss_zero_and_gradient_stop() -> None:
    student = torch.randn(5, requires_grad=True)
    teacher = student.detach()
    loss = distillation_loss(student, teacher)
    assert abs(float(loss)) < 1e-14
    student2 = torch.randn(5, generator=torch.Generator().manual_seed(0), requires_grad=True)
    teacher2 = torch.randn(5, generator=torch.Generator().manual_seed(1), requires_grad=True)
    loss2 = distillation_loss(student2, teacher2)
    loss2.backward()
    assert student2.grad is not None
    assert teacher2.grad is None, "teacher targets must be stop-gradient"


def test_teacher_score_matches_noisy_mdn(teacher) -> None:
    teacher_wrapper = MDNScoreTeacher(teacher)
    batch = 6
    u = torch.randn(batch, generator=torch.Generator().manual_seed(2))
    c = torch.randn(batch, 5, generator=torch.Generator().manual_seed(3))
    target = torch.randint(0, 5, (batch,))
    for sigma in (0.2, 0.6, 0.9):
        got = teacher_wrapper.score(u, c, target, sigma)
        ref = noisy_mdn_score(teacher, u, c, target, sigma)
        assert torch.allclose(got, ref, atol=1e-12)


def test_dsm_plus_distillation_value() -> None:
    dsm = torch.tensor(0.5, dtype=torch.float64)
    distill = torch.tensor(2.0, dtype=torch.float64)
    assert abs(float(dsm_plus_distillation(dsm, distill, 0.1)) - 0.7) < 1e-12


def test_distillation_trainer_smoke(data) -> None:
    cfg, splits, teacher, device, dtype = data
    before = {name: value.clone() for name, value in teacher.state_dict().items()}
    trainer = DistillationTrainer(cfg, splits, seed=0, device=device, dtype=dtype,
                                  teacher_mdn=teacher, beta=1.0)
    result = trainer.fit()
    assert len(result.history) == 2
    assert np.isfinite(result.history[-1].get("val_distill", float("nan")))
    for name, value in teacher.state_dict().items():
        assert torch.allclose(before[name], value), f"teacher parameter {name} changed during distillation"


def test_teacher_and_student_share_noise_scale(teacher) -> None:
    """Distillation teacher score is evaluated at the student's own sigma (same u, c, sigma)."""
    teacher_wrapper = MDNScoreTeacher(teacher)
    batch = 4
    u = torch.randn(batch, generator=torch.Generator().manual_seed(4))
    c = torch.randn(batch, 5, generator=torch.Generator().manual_seed(5))
    target = torch.randint(0, 5, (batch,))
    for sigma in (0.3, 0.7):
        reference = noisy_mdn_score(teacher, u, c, target, sigma)
        got = teacher_wrapper.score(u, c, target, sigma)
        assert torch.allclose(got, reference, atol=1e-12)


def test_distillation_trainer_uses_same_batch_for_teacher(data) -> None:
    """Trainer-level alignment: teacher is called with exactly the student's (u, c, target, sigma)."""
    import copy

    from sadiff.config import deep_merge

    cfg, splits, teacher, device, dtype = data
    cfg2 = deep_merge(cfg, {"diffusion": {"steps": 5, "eval_every": 5}})
    trainer = DistillationTrainer(cfg2, splits, seed=0, device=device, dtype=dtype,
                                  teacher_mdn=copy.deepcopy(teacher), beta=1.0)
    recorded = {}

    def spy(u, c, target, sigma):
        recorded["u"] = u.detach().clone()
        recorded["c"] = c.detach().clone()
        recorded["target"] = target.detach().clone()
        recorded["sigma"] = torch.as_tensor(sigma).detach().clone()
        return trainer.teacher.score(u, c, target, sigma)

    trainer.distill_teacher = spy
    batch = trainer._sample_train_batch()
    parts = trainer._loss_parts(batch, create_graph=False)
    assert torch.allclose(recorded["u"], batch["u"])
    assert torch.allclose(recorded["c"], batch["c"])
    assert torch.equal(recorded["target"], batch["target"])
    assert torch.allclose(recorded["sigma"], torch.as_tensor(batch["sigma"]))
    assert float(parts["distill"]) >= 0.0


def test_teacher_and_student_share_noise_scale(teacher) -> None:
    teacher_wrapper = MDNScoreTeacher(teacher)
    batch = 4
    u = torch.randn(batch, generator=torch.Generator().manual_seed(4))
    c = torch.randn(batch, 5, generator=torch.Generator().manual_seed(5))
    target = torch.randint(0, 5, (batch,))
    for sigma in (0.3, 0.7):
        reference = noisy_mdn_score(teacher, u, c, target, sigma)
        got = teacher_wrapper.score(u, c, target, sigma)
        assert torch.allclose(got, reference, atol=1e-12)


@pytest.fixture()
def teacher(m35_teacher):
    return m35_teacher


@pytest.fixture()
def data(m35_data, m35_teacher):
    return m35_data["cfg"], m35_data["splits"], m35_teacher, m35_data["device"], m35_data["dtype"]
