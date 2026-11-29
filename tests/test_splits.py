"""Independent split / standardisation tests (M0)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np
import pytest
import torch

from sadiff.config import load_config
from sadiff.data.dgp import DGPParams, SyntheticDGP
from sadiff.data.splits import Standardizer, build_splits

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
SMALL_SPLITS = {
    "data": {
        "splits": {
            "burn_in": 50,
            "train": {"n": 1500},
            "cal": {"n": 400},
            "val": {"n": 400},
            "test": {"n": 400},
        }
    }
}


@pytest.fixture(scope="module")
def split_data():
    cfg = load_config(CONFIG_DIR / "base.yaml", SMALL_SPLITS)
    dgp = SyntheticDGP(DGPParams.from_config(cfg["data"]))
    return build_splits(dgp, cfg["data"], seed=0)


def test_split_shapes_and_seeds(split_data) -> None:
    assert set(split_data.raw) == {"train", "cal", "val", "test"}
    assert split_data.raw["train"].shape == (1500, 5)
    assert split_data.raw["test"].shape == (400, 5)
    assert len(set(split_data.seeds.values())) == 4
    assert split_data.seeds["train"] == 10001
    assert split_data.seeds["test"] == 40001


def test_standardizer_fitted_on_train_only(split_data) -> None:
    train = split_data.raw["train"]
    np.testing.assert_allclose(split_data.standardizer.mean, train.mean(axis=0))
    np.testing.assert_allclose(split_data.standardizer.std, train.std(axis=0))
    train_std = split_data.std["train"]
    np.testing.assert_allclose(train_std.mean(axis=0), 0.0, atol=1e-10)
    np.testing.assert_allclose(train_std.std(axis=0), 1.0, atol=1e-10)


def test_splits_are_independent_trajectories(split_data) -> None:
    for other in ("cal", "val", "test"):
        for node in range(5):
            corr = np.corrcoef(split_data.raw["train"][:400, node], split_data.raw[other][:400, node])[0, 1]
            assert abs(corr) < 0.2, f"train vs {other} node {node} corr={corr}"


def test_build_deterministic() -> None:
    cfg = load_config(CONFIG_DIR / "base.yaml", SMALL_SPLITS)
    dgp = SyntheticDGP(DGPParams.from_config(cfg["data"]))
    a = build_splits(dgp, cfg["data"], seed=0)
    b = build_splits(dgp, cfg["data"], seed=0)
    c = build_splits(dgp, cfg["data"], seed=1)
    np.testing.assert_array_equal(a.raw["train"], b.raw["train"])
    assert not np.allclose(a.raw["train"], c.raw["train"])
    assert a.seeds["train"] != c.seeds["train"]


def test_sample_batch_alignment(split_data) -> None:
    device, dtype = torch.device("cpu"), torch.float64
    rng_a = np.random.default_rng(5)
    rng_b = np.random.default_rng(5)
    cond, values, target = split_data.sample_batch("val", 64, rng_a, device, dtype)
    x = split_data.std["val"]
    t = rng_b.integers(1, x.shape[0], size=64)
    target_np = rng_b.integers(0, split_data.n_nodes, size=64)
    np.testing.assert_allclose(cond.numpy(), x[t - 1])
    np.testing.assert_allclose(values.numpy(), x[t, target_np])
    np.testing.assert_array_equal(target.numpy(), target_np)


def test_sample_conditions_fixed_target(split_data) -> None:
    device, dtype = torch.device("cpu"), torch.float32
    cond, values = split_data.sample_conditions("val", 3, 32, np.random.default_rng(0), device, dtype)
    assert cond.shape == (32, 5) and values.shape == (32,)
    assert cond.dtype == dtype


def test_test_split_guard(split_data) -> None:
    """Test split must be refused unless explicitly allowed (protocol §5)."""
    device, dtype = torch.device("cpu"), torch.float32
    with pytest.raises(PermissionError):
        split_data.sample_batch("test", 8, np.random.default_rng(0), device, dtype)
    with pytest.raises(PermissionError):
        split_data.sample_conditions("test", 0, 8, np.random.default_rng(0), device, dtype)
    cond, values, target = split_data.sample_batch(
        "test", 8, np.random.default_rng(0), device, dtype, allow_test=True
    )
    assert cond.shape == (8, 5) and values.shape == (8,) and target.shape == (8,)


def test_standardizer_floor() -> None:
    raw = np.zeros((100, 3))
    raw[:, 1] = np.arange(100)
    std = Standardizer.fit(raw)
    assert (std.std >= 1e-3).all()
