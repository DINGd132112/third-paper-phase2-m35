"""Oracle score / score-Jacobian tests (M0 math)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from sadiff.config import load_config
from sadiff.data.dgp import FAMILIES, DGPParams, SyntheticDGP
from sadiff.data.oracle import Oracle
from sadiff.data.splits import Standardizer

torch.set_default_dtype(torch.float64)
CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
LEVELS = ((0.9972, 0.0747), (0.6, 0.8), (0.0753, 0.9972))


def build(family: str):
    cfg = load_config(CONFIG_DIR / "base.yaml", {"data": {"family": family}})
    dgp = SyntheticDGP(DGPParams.from_config(cfg["data"]))
    standardizer = Standardizer.fit(dgp.sample(3000, seed=1, burn_in=100))
    oracle = Oracle(dgp, standardizer, dtype=torch.float64, device=torch.device("cpu"))
    rng = np.random.default_rng(11)
    n = 40
    x = standardizer.transform(dgp.sample(2000, seed=2, burn_in=100))
    t = rng.integers(1, x.shape[0], n)
    target = rng.integers(0, 5, n)
    cond = torch.tensor(x[t - 1])
    y = torch.tensor(x[t, target])
    return dgp, oracle, cond, y, torch.tensor(target)


@pytest.mark.parametrize("family", FAMILIES)
def test_true_adjacency(family: str) -> None:
    dgp, oracle, _, _, _ = build(family)
    expected = np.zeros((5, 5))
    expected[0, 2] = expected[1, 3] = expected[0, 4] = expected[1, 4] = 1.0
    np.testing.assert_array_equal(oracle.true_adjacency(), expected)


def test_gaussian_params_std_matches_manual() -> None:
    dgp, oracle, cond, _, _ = build("gaussian")
    std = oracle.standardizer
    for node in (2, 4):
        params = oracle.params_std(node, cond)
        c_raw = std.mean + std.std * cond.numpy()
        loc_raw = np.zeros(cond.shape[0])
        for src, coef in dgp.parents(node):
            loc_raw = loc_raw + coef * c_raw[:, src]
        loc_raw = loc_raw + dgp.node_phi[node] * c_raw[:, node]
        expected_loc = (loc_raw - std.mean[node]) / std.std[node]
        np.testing.assert_allclose(params["loc"].numpy(), expected_loc, atol=1e-12)
        np.testing.assert_allclose(
            params["scale"].numpy(), np.full(cond.shape[0], dgp.node_scale[node] / std.std[node]), atol=1e-12
        )


def test_mixture_pi_symmetry_and_t_scale() -> None:
    _, oracle, _, _, _ = build("mixture")
    std = oracle.standardizer
    # condition with w = 0 for node 2: set the parent (node 0) lag to its mean
    cond = torch.zeros(4, 5)
    cond[:, 0] = -float(std.mean[0] / std.std[0])     # c_raw[0] = 0 -> w = 0
    params = oracle.params_std(2, cond)
    np.testing.assert_allclose(params["pi"][:, 0].numpy(), np.full(4, 0.5), atol=1e-12)

    _, oracle_t, _, _, _ = build("student_t")
    std_t = oracle_t.standardizer
    cond = torch.zeros(4, 5)
    cond[:, 0] = torch.tensor([-1.0, 0.0, 1.0, 2.0])
    params = oracle_t.params_std(2, cond)
    w_raw = std_t.mean[0] + std_t.std[0] * cond[:, 0].numpy()
    expected = (dgp_scale(2) / std_t.std[2]) * np.exp(1.0 * np.tanh(w_raw))
    np.testing.assert_allclose(params["scale"].numpy(), expected, rtol=1e-12)


def dgp_scale(node: int) -> float:
    return 1.0


@pytest.mark.parametrize("family", FAMILIES)
def test_noised_score_jacobian_matches_finite_difference(family: str) -> None:
    _, oracle, cond, y, target = build(family)
    for node in (2, 3, 4):
        mask = target == node
        if not mask.any():
            continue
        c = cond[mask][:8].clone()
        n_sel = c.shape[0]
        u = (0.6 * y[mask][:n_sel] + 0.8 * torch.randn(n_sel, dtype=torch.float64)).to(torch.float64)
        for alpha, sigma in LEVELS:
            _, jac = oracle.noised_score_and_jacobian(node, u, c, alpha, sigma)
            h = 1e-6
            jac_fd = torch.zeros_like(jac)
            for j in range(5):
                dc = torch.zeros_like(c)
                dc[:, j] = h
                sp = oracle.noised_score(node, u, c + dc, alpha, sigma)
                sm = oracle.noised_score(node, u, c - dc, alpha, sigma)
                jac_fd[:, j] = (sp - sm) / (2 * h)
            assert torch.allclose(jac, jac_fd, atol=2e-7), (family, node, sigma, float((jac - jac_fd).abs().max()))


@pytest.mark.parametrize("family", FAMILIES)
def test_cross_edge_jacobian_zero_or_nonzero(family: str) -> None:
    """Non-edges must be exactly zero; true edges must be clearly non-zero."""
    dgp, oracle, cond, _, target = build(family)
    adjacency = oracle.true_adjacency()
    batch = cond.shape[0]
    target = torch.zeros(batch, dtype=torch.long)   # use node 2
    y = torch.zeros(batch, dtype=torch.float64)
    eps = torch.randn(batch, dtype=torch.float64)
    for alpha, sigma in LEVELS:
        u = alpha * y + sigma * eps
        s, jac = oracle.batch_noised_score_and_jacobian(u, cond, target, alpha, sigma)
        for src in range(5):
            if src == 2:
                continue
            col = jac[:, src]
            if adjacency[src, 2] > 0:
                assert col.abs().max() > 1e-3
            else:
                assert col.abs().max() < 1e-12

    # target 4 has two parents; other conditions must be exactly zero
    target = torch.full((batch,), 4, dtype=torch.long)
    u = 0.6 * y + 0.8 * eps
    _, jac = oracle.batch_noised_score_and_jacobian(u, cond, target, 0.6, 0.8)
    for src in (2, 3):
        assert jac[:, src].abs().max() < 1e-12
    for src in (0, 1):
        assert jac[:, src].abs().max() > 1e-3


@pytest.mark.parametrize("family", FAMILIES)
def test_batch_matches_per_target_loop(family: str) -> None:
    _, oracle, cond, y, target = build(family)
    batch = cond.shape[0]
    u = (0.6 * y + 0.8 * torch.randn(batch, dtype=torch.float64)).to(torch.float64)
    s_batch, jac_batch = oracle.batch_noised_score_and_jacobian(u, cond, target, 0.6, 0.8)
    for node in torch.unique(target).tolist():
        mask = target == node
        s_node, jac_node = oracle.noised_score_and_jacobian(int(node), u[mask], cond[mask], 0.6, 0.8)
        np.testing.assert_allclose(s_batch[mask].numpy(), s_node.numpy(), atol=1e-10)
        np.testing.assert_allclose(jac_batch[mask].numpy(), jac_node.numpy(), atol=1e-10)


def test_dependence_mechanism_in_standardised_space() -> None:
    """The oracle conditional parameters must reflect the family-specific mechanism."""
    for family in FAMILIES:
        _, oracle, cond, _, _ = build(family)
        low = torch.zeros(1, 5, dtype=torch.float64)
        high = torch.zeros(1, 5, dtype=torch.float64)
        low[:, 0] = -2.0
        high[:, 0] = 2.0   # parent node 0 of target 2
        p_low = oracle.params_std(2, low)
        p_high = oracle.params_std(2, high)
        if family == "gaussian":
            assert abs(float(p_low["loc"] - p_high["loc"])) > 0.5
        elif family == "mixture":
            mean_low = float((p_low["pi"] * p_low["mu"]).sum())
            mean_high = float((p_high["pi"] * p_high["mu"]).sum())
            assert abs(mean_low - mean_high) < 1e-12
            assert abs(float(p_low["pi"][0, 0] - p_high["pi"][0, 0])) > 0.1
        else:
            assert abs(float(p_low["loc"] - p_high["loc"])) < 1e-12
            assert abs(float(p_low["scale"] / p_high["scale"] - 1.0)) > 0.5


def test_gaussian_jacobian_analytic_formula() -> None:
    dgp, oracle, cond, _, _ = build("gaussian")
    std = oracle.standardizer
    node = 4
    u = torch.randn(cond.shape[0], dtype=torch.float64)
    for alpha, sigma in LEVELS:
        _, jac = oracle.noised_score_and_jacobian(node, u, cond, alpha, sigma)
        scale_std = dgp.node_scale[node] / std.std[node]
        var = alpha ** 2 * scale_std ** 2 + sigma ** 2
        expected = torch.zeros_like(jac)
        for src, coef in dgp.parents(node):
            expected[:, src] = alpha * coef * (std.std[src] / std.std[node]) / var
        expected_self = alpha * dgp.node_phi[node] / var
        expected[:, node] = expected_self
        np.testing.assert_allclose(jac.numpy(), expected.numpy(), atol=1e-12)
