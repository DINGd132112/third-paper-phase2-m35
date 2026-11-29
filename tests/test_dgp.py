"""DGP construction, sampling, true graph and innovation-family tests (M0)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np
import pytest

from sadiff.config import load_config
from sadiff.data.dgp import FAMILIES, DGPParams, SyntheticDGP

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


@pytest.fixture(scope="module")
def base_cfg() -> Dict:
    return load_config(CONFIG_DIR / "base.yaml")


def make_dgp(base_cfg: Dict, family: str) -> SyntheticDGP:
    cfg = load_config(CONFIG_DIR / "base.yaml", {"data": {"family": family}})
    return SyntheticDGP(DGPParams.from_config(cfg["data"]))


def test_families_constant() -> None:
    assert FAMILIES == ("gaussian", "mixture", "student_t")


def test_params_from_config(base_cfg: Dict) -> None:
    params = DGPParams.from_config(base_cfg["data"])
    assert params.n_nodes == 5
    assert [node for node, _, _ in params.sources] == [0, 1]
    assert [node for node, _, _ in params.targets] == [2, 3, 4]
    assert params.edges == ((0, 2, 0.8), (1, 3, 0.9), (0, 4, 0.6), (1, 4, 0.6))


def test_invalid_node_coverage(base_cfg: Dict) -> None:
    bad = {**base_cfg["data"]}
    bad["targets"] = {"nodes": [2, 3, 3], "phi": [0.5, 0.4, 0.5], "scale": [1.0, 1.0, 1.0]}
    with pytest.raises(ValueError):
        DGPParams.from_config(bad)


@pytest.mark.parametrize("family", FAMILIES)
def test_true_adjacency(base_cfg: Dict, family: str) -> None:
    dgp = make_dgp(base_cfg, family)
    adj = dgp.true_adjacency()
    expected = np.zeros((5, 5))
    expected[0, 2] = expected[1, 3] = expected[0, 4] = expected[1, 4] = 1.0
    np.testing.assert_array_equal(adj, expected)
    # parents
    assert dgp.parents(2) == [(0, 0.8)]
    assert dgp.parents(4) == [(0, 0.6), (1, 0.6)]
    assert dgp.parents(0) == []


@pytest.mark.parametrize("family", FAMILIES)
def test_sampling_deterministic_and_finite(base_cfg: Dict, family: str) -> None:
    dgp = make_dgp(base_cfg, family)
    a = dgp.sample(600, seed=123, burn_in=50)
    b = dgp.sample(600, seed=123, burn_in=50)
    c = dgp.sample(600, seed=124, burn_in=50)
    np.testing.assert_array_equal(a, b)
    assert not np.allclose(a, c)
    assert a.shape == (600, 5)
    assert np.isfinite(a).all()


@pytest.mark.parametrize("family", FAMILIES)
def test_stationarity_sanity(base_cfg: Dict, family: str) -> None:
    dgp = make_dgp(base_cfg, family)
    x = dgp.sample(4000, seed=7, burn_in=200)
    assert np.abs(x.mean(axis=0)).max() < 2.0
    std = x.std(axis=0)
    assert (std > 0.1).all() and (std < 10.0).all()


def test_mixture_innovation_moments(base_cfg: Dict) -> None:
    dgp = make_dgp(base_cfg, "mixture")
    rng = np.random.default_rng(0)
    w = 0.7
    scale = 1.0
    draws = np.array([dgp._innovation(rng, scale, w) for _ in range(40000)])
    # moment-matched construction: E[eta|w]=0 and Var[eta|w]=scale^2, independent of w
    assert abs(draws.mean()) < 0.03
    assert abs(draws.var() - scale ** 2) < 0.02
    other = np.array([dgp._innovation(rng, scale, -1.4) for _ in range(40000)])
    assert abs(other.mean()) < 0.03
    assert abs(other.var() - scale ** 2) < 0.02


def test_mixture_higher_moment_dependence(base_cfg: Dict) -> None:
    """Dependence must be visible in skewness (higher order), not mean/variance."""
    dgp = make_dgp(base_cfg, "mixture")
    rng = np.random.default_rng(1)
    lo = np.array([dgp._innovation(rng, 1.0, -2.0) for _ in range(40000)])
    hi = np.array([dgp._innovation(rng, 1.0, 2.0) for _ in range(40000)])

    def skew(z: np.ndarray) -> float:
        z = (z - z.mean()) / z.std()
        return float(np.mean(z ** 3))

    assert abs(skew(lo) - skew(hi)) > 0.15


def test_student_t_scale_dependence(base_cfg: Dict) -> None:
    dgp = make_dgp(base_cfg, "student_t")
    rng = np.random.default_rng(2)
    lo = np.array([dgp._innovation(rng, 1.0, -1.0) for _ in range(60000)])
    hi = np.array([dgp._innovation(rng, 1.0, 1.0) for _ in range(60000)])
    expected_ratio = np.exp(1.0 * (np.tanh(1.0) - np.tanh(-1.0)))
    ratio = hi.std() / lo.std()
    assert abs(ratio / expected_ratio - 1.0) < 0.15


def test_dependence_mechanism_is_family_specific(base_cfg: Dict) -> None:
    """Verify the three families differ exactly in *where* the parent dependence lives.

    - gaussian : conditional mean depends on the parent lag;
    - mixture  : conditional mean and variance are parent-independent, higher moments change;
    - student_t: conditional mean parent-independent, conditional variance changes.
    """

    def binned_stats(family: str, n: int = 48000, bins: int = 6):
        dgp = make_dgp(base_cfg, family)
        x = dgp.sample(n + 1, seed=5, burn_in=100)
        target, parent = 2, 0
        resid = x[1:, target] - dgp.node_phi[target] * x[:-1, target]
        par = x[:-1, parent]
        edges = np.quantile(par, np.linspace(0, 1, bins + 1))
        means, vars_, skews = [], [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            mask = (par >= lo) & (par < hi)
            r = resid[mask]
            r = (r - r.mean()) / r.std()
            means.append(float(resid[mask].mean()))
            vars_.append(float(resid[mask].var()))
            skews.append(float(np.mean(r ** 3)))
        return np.array(means), np.array(vars_), np.array(skews)

    g_mean, g_var, _ = binned_stats("gaussian")
    assert abs(g_mean[0] - g_mean[-1]) > 0.5      # mean dependence visible
    assert g_var.max() / g_var.min() < 1.25       # variance roughly constant
    m_mean, m_var, m_skew = binned_stats("mixture")
    assert np.abs(m_mean).max() < 0.06            # conditional mean parent-independent
    assert m_var.max() / m_var.min() < 1.25       # conditional variance parent-independent
    assert m_skew.max() - m_skew.min() > 0.2      # higher-moment dependence present
    t_mean, t_var, _ = binned_stats("student_t")
    assert np.abs(t_mean).max() < 0.08            # conditional mean parent-independent
    assert t_var.max() / t_var.min() > 2.0        # scale/variance dependence present
