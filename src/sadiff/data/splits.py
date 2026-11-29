"""Independent trajectory splits, train-only standardisation and batch sampling.

Rules (docs/PROTOCOL.md §1.3):
- Train / Cal / Val / Test are generated from **distinct seeds** (seed_base + run seed).
- The per-node mean/std used for standardisation is fitted on the **Train** trajectory only.
- Condition at time ``t`` is the standardised lag vector ``x_{t-1}``; target is ``x_{t,i}``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Tuple

import numpy as np
import torch
from torch import Tensor

from .dgp import SPLIT_NAMES, SyntheticDGP


@dataclass(frozen=True)
class Standardizer:
    """Per-node affine standardisation fitted on Train only."""

    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, raw_train: np.ndarray, std_floor: float = 1e-3) -> "Standardizer":
        mean = np.asarray(raw_train, dtype=np.float64).mean(axis=0)
        std = np.asarray(raw_train, dtype=np.float64).std(axis=0)
        return cls(mean=mean, std=np.maximum(std, float(std_floor)))

    def transform(self, raw: np.ndarray) -> np.ndarray:
        return (np.asarray(raw, dtype=np.float64) - self.mean) / self.std

    def to_tensors(self, device: torch.device, dtype: torch.dtype) -> Tuple[Tensor, Tensor]:
        return (
            torch.tensor(self.mean, dtype=dtype, device=device),
            torch.tensor(self.std, dtype=dtype, device=device),
        )


@dataclass
class SplitData:
    """Container with raw and standardised trajectories for the four splits.

    All samplers **refuse the Test split by default** (``allow_test=False``); only the
    final M3 evaluation may explicitly pass ``allow_test=True`` (protocol §5).
    """

    raw: Dict[str, np.ndarray]
    std: Dict[str, np.ndarray]
    standardizer: Standardizer
    seeds: Dict[str, int]
    n_nodes: int

    @staticmethod
    def _check_split_allowed(split: str, allow_test: bool) -> None:
        if split not in SPLIT_NAMES:
            raise ValueError(f"unknown split: {split!r}")
        if split == "test" and not allow_test:
            raise PermissionError(
                "refusing to sample the Test split: pass allow_test=True only for the "
                "final M3 evaluation (protocol §5)"
            )

    def sample_batch(
        self,
        split: str,
        n: int,
        rng: np.random.Generator,
        device: torch.device,
        dtype: torch.dtype,
        allow_test: bool = False,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """Draw ``n`` random (condition, target, node) samples from one split."""
        self._check_split_allowed(split, allow_test)
        x = self.std[split]
        t = rng.integers(1, x.shape[0], size=int(n))
        target = rng.integers(0, self.n_nodes, size=int(n))
        cond = x[t - 1]
        values = x[t, target]
        return (
            torch.tensor(cond, dtype=dtype, device=device),
            torch.tensor(values, dtype=dtype, device=device),
            torch.tensor(target, dtype=torch.long, device=device),
        )

    def sample_conditions(
        self,
        split: str,
        target: int,
        n: int,
        rng: np.random.Generator,
        device: torch.device,
        dtype: torch.dtype,
        allow_test: bool = False,
    ) -> Tuple[Tensor, Tensor]:
        """Draw ``n`` (condition, target value) pairs for a fixed target node."""
        self._check_split_allowed(split, allow_test)
        x = self.std[split]
        t = rng.integers(1, x.shape[0], size=int(n))
        cond = x[t - 1]
        values = x[t, int(target)]
        return (
            torch.tensor(cond, dtype=dtype, device=device),
            torch.tensor(values, dtype=dtype, device=device),
        )


def build_splits(dgp: SyntheticDGP, data_cfg: Mapping[str, Any], seed: int = 0) -> SplitData:
    """Generate the four independent trajectories and standardise them."""
    split_cfg = data_cfg["splits"]
    burn_in = int(split_cfg.get("burn_in", 200))
    seeds: Dict[str, int] = {}
    raw: Dict[str, np.ndarray] = {}
    for name in SPLIT_NAMES:
        spec = split_cfg[name]
        actual_seed = int(spec["seed_base"]) + int(seed)
        if actual_seed in seeds.values():
            raise ValueError(f"duplicate split seed {actual_seed} for split {name}")
        seeds[name] = actual_seed
        raw[name] = dgp.sample(int(spec["n"]), actual_seed, burn_in)

    shapes = {name: arr.shape for name, arr in raw.items()}
    n_nodes = dgp.params.n_nodes
    for name, shape in shapes.items():
        if shape[1] != n_nodes:
            raise ValueError(f"split {name} has {shape[1]} nodes, expected {n_nodes}")
        if not np.isfinite(raw[name]).all():
            raise ValueError(f"split {name} contains non-finite values")

    standardizer = Standardizer.fit(raw["train"])
    std = {name: standardizer.transform(arr) for name, arr in raw.items()}
    return SplitData(raw=raw, std=std, standardizer=standardizer, seeds=seeds, n_nodes=n_nodes)
