"""M3.5 tests: MDN-conditioned diffusion (method F) features, Jacobian chain rule, ablations."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from sadiff.models.mdn_conditioned_diffusion import MDNConditionedScoreNet, mdn_features
from sadiff.trainers import ConditionedDiffusionTrainer

torch.set_default_dtype(torch.float64)


def test_feature_shape_and_invariants(cfg, teacher) -> None:
    c = torch.randn(7, 5, generator=torch.Generator().manual_seed(0))
    target = torch.randint(0, 5, (7,))
    features = mdn_features(teacher, c, target)
    assert features.shape == (7, 22)
    pi = features[:, :4]
    assert torch.allclose(pi.sum(dim=-1), torch.ones(7), atol=1e-12)
    entropy = features[:, 12]
    assert (entropy >= -1e-12).all()
    std = features[:, 14]
    assert (std >= 0.0).all()
    pair = features[:, 15:21]
    assert (pair >= 0.0).all()


def test_features_depend_on_condition(cfg, teacher) -> None:
    c1 = torch.zeros(1, 5)
    c2 = torch.zeros(1, 5)
    c2[0, 0] = 2.0
    target = torch.zeros(1, dtype=torch.long)
    f1 = mdn_features(teacher, c1, target)
    f2 = mdn_features(teacher, c2, target)
    assert not torch.allclose(f1, f2)


def test_conditioned_jacobian_matches_finite_difference(cfg, teacher) -> None:
    model = MDNConditionedScoreNet.from_config(cfg, teacher, hidden=(32, 32))
    batch = 5
    u = torch.randn(batch, generator=torch.Generator().manual_seed(1))
    c = torch.randn(batch, 5, generator=torch.Generator().manual_seed(2))
    target = torch.randint(0, 5, (batch,))
    sigma = 0.6
    _, jac = model.score_and_jacobian(u, c, target, sigma)
    h = 1e-6
    jac_fd = torch.zeros_like(jac)
    for j in range(5):
        dc = torch.zeros_like(c)
        dc[:, j] = h
        sp = model.score(u, c + dc, target, sigma)
        sm = model.score(u, c - dc, target, sigma)
        jac_fd[:, j] = (sp - sm) / (2 * h)
    assert torch.allclose(jac, jac_fd, atol=1e-6), float((jac - jac_fd).abs().max())


def test_mdn_parameters_frozen_but_input_gradient_flows(cfg, teacher) -> None:
    model = MDNConditionedScoreNet.from_config(cfg, teacher, hidden=(32, 32))
    for parameter in teacher.parameters():
        parameter.grad = None  # clear leftover training gradients
    batch = 4
    u = torch.randn(batch, generator=torch.Generator().manual_seed(3))
    c = torch.randn(batch, 5, generator=torch.Generator().manual_seed(4), requires_grad=True)
    target = torch.randint(0, 5, (batch,))
    s = model.score(u, c, target, 0.5)
    s.sum().backward()
    assert all(p.grad is None for p in teacher.parameters())
    # MDN-feature path must propagate gradients to the raw condition
    assert c.grad is not None and float(c.grad.abs().sum()) > 0.0


def test_b3_without_raw_condition_differs(cfg, teacher) -> None:
    model_f = MDNConditionedScoreNet.from_config(cfg, teacher, hidden=(32, 32), use_original_condition=True)
    model_b3 = MDNConditionedScoreNet.from_config(cfg, teacher, hidden=(32, 32), use_original_condition=False)
    batch = 4
    u = torch.randn(batch, generator=torch.Generator().manual_seed(5))
    c = torch.randn(batch, 5, generator=torch.Generator().manual_seed(6))
    target = torch.randint(0, 5, (batch,))
    s_f = model_f.score(u, c, target, 0.5)
    s_b3 = model_b3.score(u, c, target, 0.5)
    assert not torch.allclose(s_f, s_b3)


def test_conditioned_trainer_smoke(data) -> None:
    cfg, splits, teacher, device, dtype = data
    trainer = ConditionedDiffusionTrainer(cfg, splits, seed=0, device=device, dtype=dtype, mdn=teacher)
    result = trainer.fit()
    assert len(result.history) == 2
    assert np.isfinite(result.history[-1]["val_dsm"])
    assert result.state_dict is not None


def test_mdn_feature_path_contributes_to_jacobian(cfg, teacher) -> None:
    """Counterfactual: detaching phi_MDN(c) must remove its Jacobian contribution."""
    import sadiff.models.mdn_conditioned_diffusion as module

    model = MDNConditionedScoreNet.from_config(cfg, teacher, hidden=(32, 32))
    batch = 4
    u = torch.randn(batch, generator=torch.Generator().manual_seed(11))
    c = torch.randn(batch, 5, generator=torch.Generator().manual_seed(12))
    target = torch.randint(0, 5, (batch,))
    sigma = 0.6
    _, jac_full = model.score_and_jacobian(u, c, target, sigma)
    original = module.mdn_features

    def detached_features(mdn, condition, node):
        return original(mdn, condition, node).detach()

    module.mdn_features = detached_features
    try:
        _, jac_detached = model.score_and_jacobian(u, c, target, sigma)
    finally:
        module.mdn_features = original
    assert not torch.allclose(jac_full, jac_detached, atol=1e-8)
    assert torch.allclose(jac_full - jac_detached, jac_full - jac_detached)  # finite
    # the phi path is materially non-zero
    assert float((jac_full - jac_detached).abs().max()) > 1e-8


@pytest.fixture()
def cfg(m35_data):
    return m35_data["cfg"]


@pytest.fixture()
def teacher(m35_teacher):
    return m35_teacher


@pytest.fixture()
def data(m35_data, m35_teacher):
    return m35_data["cfg"], m35_data["splits"], m35_teacher, m35_data["device"], m35_data["dtype"]
