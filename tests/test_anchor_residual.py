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


@pytest.fixture()
def cfg(m35_data):
    return m35_data["cfg"]


@pytest.fixture()
def teacher(m35_teacher):
    return m35_teacher


@pytest.fixture()
def data(m35_data, m35_teacher):
    return m35_data["cfg"], m35_data["splits"], m35_teacher, m35_data["device"], m35_data["dtype"]
