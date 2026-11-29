"""Synthetic data generating processes (M0, frozen in docs/PROTOCOL.md §1)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np

FAMILIES: Tuple[str, ...] = ("gaussian", "mixture", "student_t")
SPLIT_NAMES: Tuple[str, ...] = ("train", "cal", "val", "test")


@dataclass(frozen=True)
class DGPParams:
    """Frozen DGP hyper-parameters (see PROTOCOL §1)."""

    n_nodes: int
    family: str
    sources: Tuple[Tuple[int, float, float], ...]   # (node, phi, scale)
    targets: Tuple[Tuple[int, float, float], ...]   # (node, phi, scale)
    edges: Tuple[Tuple[int, int, float], ...]       # (source, destination, mean_coef)
    mixture_c: float
    mixture_m: float
    student_nu: float
    student_a: float

    @classmethod
    def from_config(cls, data_cfg: Mapping[str, Any]) -> "DGPParams":
        family = str(data_cfg["family"])
        if family not in FAMILIES:
            raise ValueError(f"unknown DGP family: {family!r}")
        n_nodes = int(data_cfg["n_nodes"])
        sources = tuple(
            (int(node), float(phi), float(scale))
            for node, phi, scale in zip(
                data_cfg["sources"]["nodes"], data_cfg["sources"]["phi"], data_cfg["sources"]["scale"]
            )
        )
        targets = tuple(
            (int(node), float(phi), float(scale))
            for node, phi, scale in zip(
                data_cfg["targets"]["nodes"], data_cfg["targets"]["phi"], data_cfg["targets"]["scale"]
            )
        )
        edges = tuple(
            (int(e["src"]), int(e["dst"]), float(e["mean_coef"]))
            for e in data_cfg["dependence"]["edges"]
        )
        mixture = data_cfg["mixture"]
        student_t = data_cfg["student_t"]

        nodes = [node for node, _, _ in sources] + [node for node, _, _ in targets]
        if len(nodes) != n_nodes or len(set(nodes)) != n_nodes:
            raise ValueError(f"sources+targets must cover {n_nodes} distinct nodes, got {nodes}")
        for src, dst, _ in edges:
            if not (0 <= src < n_nodes and 0 <= dst < n_nodes) or src == dst:
                raise ValueError(f"invalid edge {(src, dst)}")
        if len({(src, dst) for src, dst, _ in edges}) != len(edges):
            raise ValueError("duplicate edges")

        return cls(
            n_nodes=n_nodes,
            family=family,
            sources=sources,
            targets=targets,
            edges=edges,
            mixture_c=float(mixture["c"]),
            mixture_m=float(mixture["m"]),
            student_nu=float(student_t["nu"]),
            student_a=float(student_t["a"]),
        )

    def location_coefficients(self) -> np.ndarray:
        """Matrix ``M[dst, src]`` of the conditional-location map ``E[y | x_{t-1}]``.

        All families have the own-lag coefficient ``phi``.  Only the Gaussian DGP
        carries the cross-node mean coefficients; for the mixture and Student-t
        DGPs the conditional mean has **no** parent terms and the dependence enters
        exclusively through the innovation shape/scale (higher-order and
        heteroskedastic dependence).
        """
        n = self.n_nodes
        matrix = np.zeros((n, n), dtype=np.float64)
        for node, phi, _ in self.sources + self.targets:
            matrix[node, node] = phi
        if self.family == "gaussian":
            for src, dst, coef in self.edges:
                matrix[dst, src] = coef
        return matrix


class SyntheticDGP:
    """Order-1 Markov synthetic DGP with three innovation families.

    True lagged graph is the same for all families (four edges, PROTOCOL §1.1).
    The *mechanism* through which a parent influences its child differs:

    - ``gaussian``: conditional mean contains the parent terms (mean dependence);
      innovation is homoskedastic Gaussian.
    - ``mixture``: conditional mean has no parent terms; the innovation is a
      moment-matched two-component mixture whose weights depend on ``w`` — the
      dependence lives in higher-order moments (skewness/kurtosis).
    - ``student_t``: conditional mean has no parent terms; the innovation scale is
      ``exp(a tanh w)`` — the dependence is heteroskedastic (variance-type).

    In all cases ``E[eta | w] = 0`` and the standardised target/condition space is
    shared across families.
    """

    def __init__(self, params: DGPParams):
        self.params = params
        n = params.n_nodes
        self.node_phi = np.zeros(n, dtype=np.float64)
        self.node_scale = np.zeros(n, dtype=np.float64)
        self.parent_coefs: List[List[Tuple[int, float]]] = [[] for _ in range(n)]
        for node, phi, scale in params.sources + params.targets:
            self.node_phi[node] = phi
            self.node_scale[node] = scale
        for src, dst, coef in params.edges:
            self.parent_coefs[dst].append((src, coef))
        # Conditional-location coefficients: only the Gaussian DGP uses cross-node mean terms.
        self.loc_coefs = params.location_coefficients()
        # w-weights: equal weights over parents, normalised by sqrt(|Pa|).
        self.w_weights = np.zeros((n, n), dtype=np.float64)    # [dst, src]
        for dst in range(n):
            parents = self.parent_coefs[dst]
            if parents:
                for src, _ in parents:
                    self.w_weights[dst, src] = 1.0 / np.sqrt(len(parents))

    # -- topology ---------------------------------------------------------
    def parents(self, node: int) -> List[Tuple[int, float]]:
        return list(self.parent_coefs[node])

    def true_adjacency(self) -> np.ndarray:
        """Truth matrix ``A[src, dst] = 1`` iff ``src -> dst`` (self-lag excluded)."""
        adj = np.zeros((self.params.n_nodes, self.params.n_nodes), dtype=np.float64)
        for src, dst, _ in self.params.edges:
            adj[src, dst] = 1.0
        return adj

    def condition_weights(self) -> np.ndarray:
        return self.w_weights.copy()

    # -- sampling ---------------------------------------------------------
    def _innovation(self, rng: np.random.Generator, scale: float, w: float) -> float:
        params = self.params
        family = params.family
        if family == "gaussian":
            return float(scale * rng.standard_normal())
        if family == "mixture":
            pi = 1.0 / (1.0 + np.exp(-params.mixture_c * np.tanh(w)))
            mu1 = params.mixture_m * (1.0 - pi)
            mu2 = -params.mixture_m * pi
            var = 1.0 - params.mixture_m ** 2 * pi * (1.0 - pi)
            comp = rng.random() < pi
            return float(scale * ((mu1 if comp else mu2) + np.sqrt(var) * rng.standard_normal()))
        if family == "student_t":
            return float(scale * np.exp(params.student_a * np.tanh(w)) * rng.standard_t(params.student_nu))
        raise ValueError(f"unknown family: {family!r}")

    def sample(self, n_steps: int, seed: int, burn_in: int = 200) -> np.ndarray:
        """Sample one trajectory of shape ``(n_steps, n_nodes)`` after burn-in."""
        if n_steps <= 0:
            raise ValueError("n_steps must be positive")
        params = self.params
        n = params.n_nodes
        rng = np.random.default_rng(int(seed))
        total = int(n_steps) + int(burn_in)
        x = np.zeros((total, n), dtype=np.float64)
        for t in range(1, total):
            for node in range(n):
                mean = float(x[t - 1] @ self.loc_coefs[node])
                w = float(x[t - 1] @ self.w_weights[node])
                x[t, node] = mean + self._innovation(rng, self.node_scale[node], w)
        return x[int(burn_in):].copy()
