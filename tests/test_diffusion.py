"""VP diffusion tests (M2): score conversion, DSM, autodiff Jacobian, trainer smoke."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from sadiff.config import load_config
from sadiff.data.dgp import DGPParams, SyntheticDGP
from sadiff.data.splits import build_splits
from sadiff.losses.dsm import dsm_loss
from sadiff.models.score_net import ScoreNet, diffusion_score
from sadiff.trainers.diffusion import DiffusionTrainer

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"

TINY = {
    "run": {"device": "cpu", "dtype": "float64"},
    "data": {
        "splits": {
            "burn_in": 30,
            "train": {"n": 900},
            "cal": {"n": 200},
            "val": {"n": 200},
            "test": {"n": 200},
        }
    },
    "diffusion": {
        "steps": 40,
        "eval_every": 20,
        "batch_size": 64,
        "n_eval_batches": 2,
        "eval_batch_size": 64,
        "hidden": [32, 32],
        "sigma_features": 4,
        "node_embedding": 4,
        "dsm_weight": "one",
        "jacobian": {"target": "none", "lambda_j": 0.0, "diag_every": 20},
    },
    "eval": {"n_samples": 64, "n_probe": 32},
}
torch.set_default_dtype(torch.float64)


@pytest.fixture(scope="module")
def setup():
    cfg = load_config(CONFIG_DIR / "base.yaml", TINY)
    dgp = SyntheticDGP(DGPParams.from_config(cfg["data"]))
    splits = build_splits(dgp, cfg["data"], seed=0)
    return cfg, splits


def test_score_conversion() -> None:
    torch.manual_seed(0)
    net = ScoreNet(n_nodes=5, hidden=(16,), sigma_features=4, node_embedding=4)
    batch = 16
    u = torch.randn(batch)
    sigma = torch.rand(batch) * 0.8 + 0.1
    c = torch.randn(batch, 5)
    target = torch.randint(0, 5, (batch,))
    eps = net(u, sigma, c, target)
    s = diffusion_score(net, u, sigma, c, target)
    np.testing.assert_allclose(s.detach().numpy(), (-eps / sigma).detach().numpy(), atol=1e-14)


def test_dsm_loss_value() -> None:
    eps = torch.tensor([0.5, -0.5, 1.0])
    pred = torch.zeros(3)
    assert abs(float(dsm_loss(pred, eps)) - 0.5) < 1e-12


def test_diffusion_jacobian_autodiff_vs_finite_difference() -> None:
    torch.manual_seed(0)
    net = ScoreNet(n_nodes=5, hidden=(32, 32), sigma_features=4, node_embedding=4)
    batch = 8
    u = torch.randn(batch)
    sigma = torch.rand(batch) * 0.8 + 0.1
    c = torch.randn(batch, 5, requires_grad=True)
    target = torch.randint(0, 5, (batch,))
    s = diffusion_score(net, u, sigma, c, target)
    jac = torch.autograd.grad(s.sum(), c, create_graph=True)[0]
    h = 1e-5
    jac_fd = torch.zeros_like(jac)
    for j in range(5):
        dc = torch.zeros_like(c)
        dc[:, j] = h
        with torch.no_grad():
            sp = diffusion_score(net, u, sigma, c + dc, target)
            sm = diffusion_score(net, u, sigma, c - dc, target)
        jac_fd[:, j] = (sp - sm) / (2 * h)
    assert torch.allclose(jac, jac_fd, atol=1e-7), float((jac - jac_fd).abs().max())


def test_trainer_standard_diffusion(setup) -> None:
    cfg, splits = setup
    trainer = DiffusionTrainer(cfg, splits, seed=0, device=torch.device("cpu"), dtype=torch.float64)
    result = trainer.fit()
    assert len(result.history) == 2
    assert np.isfinite(result.best_val)
    assert abs(result.best_val - min(row["val_total"] for row in result.history)) < 1e-12
    assert result.state_dict is not None
    assert not result.model.training
    assert result.grad_diagnostics == []


def test_trainer_jacobian_diagnostics(setup) -> None:
    cfg, splits = setup

    def zero_target(u, c, target, alpha, sigma):
        return torch.zeros(c.shape[0], c.shape[1], dtype=c.dtype)

    trainer = DiffusionTrainer(
        cfg, splits, seed=1, device=torch.device("cpu"), dtype=torch.float64,
        jacobian_target=zero_target, lambda_j=0.1,
    )
    result = trainer.fit()
    assert len(result.history) == 2
    assert len(result.grad_diagnostics) == 2
    record = result.grad_diagnostics[0]
    for key in ("grad_norm_dsm", "grad_norm_jacobian", "grad_cosine",
                "params_without_jacobian_grad", "n_params"):
        assert key in record
    assert np.isfinite(result.best_val)
