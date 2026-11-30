"""M3.5 tests: identical Jacobian definition across all model types (finite differences)."""

from __future__ import annotations

import pytest
import torch

from sadiff.models.diffusion_score import DiffusionScoreModel
from sadiff.models.hybrid_anchor_residual import HybridAnchorResidual
from sadiff.models.mdn_conditioned_diffusion import MDNConditionedScoreNet
from sadiff.models.mdn_diffusion_init import EncoderConditionedScoreNet
from sadiff.models.noisy_mdn_score import NoisyMDNScore
from sadiff.models.score_net import ScoreNet

torch.set_default_dtype(torch.float64)


def _check_jacobian(model, cfg, batch: int = 4, tol: float = 1e-6) -> None:
    u = torch.randn(batch, generator=torch.Generator().manual_seed(11))
    c = torch.randn(batch, 5, generator=torch.Generator().manual_seed(12))
    target = torch.randint(0, 5, (batch,))
    sigma = 0.6
    s, jac = model.score_and_jacobian(u, c, target, sigma)
    assert s.shape == (batch,)
    assert jac.shape == (batch, 5)
    h = 1e-6
    jac_fd = torch.zeros_like(jac)
    for j in range(5):
        dc = torch.zeros_like(c)
        dc[:, j] = h
        sp = model.score(u, c + dc, target, sigma)
        sm = model.score(u, c - dc, target, sigma)
        jac_fd[:, j] = (sp - sm) / (2 * h)
    assert torch.allclose(jac, jac_fd, atol=tol), f"{type(model).__name__}: {float((jac - jac_fd).abs().max())}"


def test_all_models_share_jacobian_definition(cfg, teacher, data) -> None:
    splits = data[1]
    device, dtype = data[3], data[4]
    models = {
        "diffusion": DiffusionScoreModel(ScoreNet.from_config(cfg)),
        "mdn": NoisyMDNScore(teacher),
        "hybrid": HybridAnchorResidual(anchor=teacher, residual=ScoreNet.from_config(cfg)),
        "conditioned": MDNConditionedScoreNet.from_config(cfg, teacher, hidden=(32, 32)),
        "encoder_init": EncoderConditionedScoreNet.from_config(cfg),
    }
    for name, model in models.items():
        model = model.to(device)
        _check_jacobian(model, cfg)


@pytest.fixture()
def cfg(m35_data):
    return m35_data["cfg"]


@pytest.fixture()
def teacher(m35_teacher):
    return m35_teacher


@pytest.fixture()
def data(m35_data, m35_teacher):
    return (m35_data["cfg"], m35_data["splits"], m35_teacher, m35_data["device"], m35_data["dtype"])
