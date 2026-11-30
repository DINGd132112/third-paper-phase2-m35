"""M3.5 tests: MDN Score Anchor + Residual Diffusion (method E) mathematics."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from sadiff.losses.residual_dsm import residual_dsm_loss, residual_target
from sadiff.models.diffusion_score import DiffusionScoreModel
from sadiff.models.hybrid_anchor_residual import HybridAnchorResidual
from sadiff.models.noisy_mdn_score import NoisyMDNScore
from sadiff.models.score_net import ScoreNet
from sadiff.trainers import AnchorResidualTrainer, joint_finetune

torch.set_default_dtype(torch.float64)


def make_hybrid(cfg, teacher, zero_residual: bool = False) -> HybridAnchorResidual:
    torch.manual_seed(0)
    residual = ScoreNet.from_config(cfg)
    if zero_residual:
        with torch.no_grad():
            for parameter in residual.parameters():
                parameter.zero_()
    return HybridAnchorResidual(anchor=teacher, residual=residual, freeze_anchor=True)


def test_zero_residual_reduces_to_anchor(cfg, teacher) -> None:
    hybrid = make_hybrid(cfg, teacher, zero_residual=True)
    anchor = NoisyMDNScore(teacher)
    batch = 6
    u = torch.randn(batch, generator=torch.Generator().manual_seed(1))
    c = torch.randn(batch, 5, generator=torch.Generator().manual_seed(2))
    target = torch.randint(0, 5, (batch,))
    sigma = 0.55
    s_hybrid = hybrid.score(u, c, target, sigma)
    s_anchor = anchor.score(u, c, target, sigma)
    assert torch.allclose(s_hybrid, s_anchor, atol=1e-12)
    _, j_hybrid = hybrid.score_and_jacobian(u, c, target, sigma)
    _, j_anchor = anchor.score_and_jacobian(u, c, target, sigma)
    assert torch.allclose(j_hybrid, j_anchor, atol=1e-10)


def test_hybrid_jacobian_is_sum_of_branches(cfg, teacher) -> None:
    hybrid = make_hybrid(cfg, teacher)
    batch = 6
    u = torch.randn(batch, generator=torch.Generator().manual_seed(3))
    c = torch.randn(batch, 5, generator=torch.Generator().manual_seed(4))
    target = torch.randint(0, 5, (batch,))
    sigma = 0.6
    c_req = c.clone().requires_grad_(True)
    s_anchor = hybrid.anchor_score(u, c_req, target, sigma)
    j_anchor = torch.autograd.grad(s_anchor.sum(), c_req, retain_graph=True)[0]
    s_res = hybrid.residual_score(u, c_req, target, sigma)
    j_res = torch.autograd.grad(s_res.sum(), c_req)[0]
    _, j_hybrid = hybrid.score_and_jacobian(u, c, target, sigma)
    assert torch.allclose(j_hybrid, (j_anchor + j_res).detach(), atol=1e-10)


def test_residual_target_identity(cfg, teacher) -> None:
    hybrid = make_hybrid(cfg, teacher)
    batch = 5
    u = torch.randn(batch, generator=torch.Generator().manual_seed(5))
    c = torch.randn(batch, 5, generator=torch.Generator().manual_seed(6))
    target = torch.randint(0, 5, (batch,))
    sigma = torch.full((batch,), 0.5)
    eps = torch.randn(batch, generator=torch.Generator().manual_seed(7))
    s_anchor = hybrid.anchor_score(u, c, target, sigma)
    target_residual = residual_target(eps, sigma, s_anchor)
    manual = -eps / sigma - s_anchor.detach()
    assert torch.allclose(target_residual, manual, atol=1e-12)
    assert float(residual_dsm_loss(target_residual, eps, sigma, s_anchor)) < 1e-24


def test_anchor_residual_trainer_smoke(data) -> None:
    cfg, splits, teacher, device, dtype = data
    trainer = AnchorResidualTrainer(cfg, splits, seed=0, device=device, dtype=dtype, anchor_mdn=teacher)
    result = trainer.fit()
    assert len(result.history) == 2
    assert np.isfinite(result.best_val)
    assert result.state_dict is not None


def test_joint_finetune_changes_anchor(data) -> None:
    cfg, splits, teacher, device, dtype = data
    hybrid = make_hybrid(cfg, teacher)
    before = {name: value.clone() for name, value in hybrid.anchor.state_dict().items()}
    result = joint_finetune(hybrid, cfg, splits, seed=0, device=device, dtype=dtype, steps=20)
    assert len(result.history) == 1
    changed = any(not torch.allclose(before[name], value) for name, value in result.model.anchor.state_dict().items())
    assert changed, "joint fine-tuning should update anchor parameters"


def test_joint_finetune_uses_private_anchor_copy(data) -> None:
    """A2 regression: a deep-copied anchor is mutated, the original D0 teacher stays frozen."""
    import copy

    cfg, splits, teacher, device, dtype = data
    teacher_copy = copy.deepcopy(teacher)
    hybrid = make_hybrid(cfg, teacher_copy)
    before = {name: value.clone() for name, value in teacher.state_dict().items()}
    joint_finetune(hybrid, cfg, splits, seed=0, device=device, dtype=dtype, steps=10)
    for name, value in teacher.state_dict().items():
        assert torch.allclose(before[name], value), f"D0 teacher parameter {name} was mutated by A2"


def test_residual_target_is_unbiased_for_the_residual_score(teacher) -> None:
    """Monte-Carlo: E[-eps/sigma | u, c] = s_true(u) (so E[r*] = s_true - s_anchor)."""
    import math

    from sadiff.models.base import alpha_of_sigma
    from sadiff.models.mdn import teacher_noised_log_prob

    torch.manual_seed(0)
    c = torch.randn(1, 5, generator=torch.Generator().manual_seed(21))
    target = torch.tensor([2])
    sigma = 0.6
    alpha = float(alpha_of_sigma(sigma))
    u = torch.tensor([0.25])
    n = 200000
    log_pi, mu, log_scale = teacher(c, target)
    pi = torch.exp(log_pi[0])
    comp = torch.multinomial(pi, n, replacement=True)
    y = mu[0][comp] + torch.exp(log_scale[0][comp]) * torch.randn(n)
    eps = (u - alpha * y) / sigma
    # s_true(u) = E[-eps/sigma | u, c]; the conditioning needs posterior weights
    log_weights = -0.5 * ((u - alpha * y) / sigma) ** 2
    weights = torch.softmax(log_weights, dim=0)
    mean_minus_eps_over_sigma = float((weights * (-eps / sigma)).sum())
    h = 1e-5
    s_true = float((teacher_noised_log_prob(teacher, c, target, u + h, alpha, sigma)
                    - teacher_noised_log_prob(teacher, c, target, u - h, alpha, sigma)) / (2 * h))
    assert abs(mean_minus_eps_over_sigma - s_true) < 0.15, (mean_minus_eps_over_sigma, s_true)


def test_runner_copies_teacher_for_mutating_ablations() -> None:
    from pathlib import Path

    source = (Path(__file__).resolve().parents[1] / "src" / "sadiff" / "experiments"
              / "m35_runner.py").read_text(encoding="utf-8")
    assert source.count("copy.deepcopy(teacher)") >= 2, (
        "A2 and B2 must operate on a private copy of the D0 teacher"
    )


@pytest.fixture()
def cfg(m35_data):
    return m35_data["cfg"]


@pytest.fixture()
def teacher(m35_teacher):
    return m35_teacher


@pytest.fixture()
def data(m35_data, m35_teacher):
    return m35_data["cfg"], m35_data["splits"], m35_teacher, m35_data["device"], m35_data["dtype"]
