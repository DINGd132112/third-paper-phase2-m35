"""VP conditional diffusion trainer (M2) with optional Jacobian-aware loss (M3).

Training objective (frozen):

    L = E[w(sigma) ||eps - eps_theta(u, sigma, c)||^2]  (+ lambda_J L_J)

with ``w == 1``, ``s = -eps_theta / sigma`` and
``L_J = E[||J_theta - J_target||^2]`` evaluated at the **same** target node,
condition, noise level, noise sample and ``u``. Checkpoint selection uses fixed
Validation batches only (Test is never sampled here).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

import numpy as np
import torch
from torch import Tensor

from ..data.splits import SplitData
from ..losses.distillation import distillation_loss
from ..losses.dsm import dsm_loss
from ..losses.jacobian import jacobian_loss
from ..models.schedule import VPSchedule
from ..models.score_net import ScoreNet

JacobianTarget = Callable[[Tensor, Tensor, Tensor, Tensor, Tensor], Tensor]


@dataclass
class DiffusionTrainResult:
    model: ScoreNet
    best_val: float
    best_step: int
    history: List[Dict[str, Any]] = field(default_factory=list)
    state_dict: Optional[Dict[str, Tensor]] = None
    grad_diagnostics: List[Dict[str, Any]] = field(default_factory=list)


def _dsm_weight(kind: str, sigma: Tensor) -> Optional[Tensor]:
    if kind == "one":
        return None
    if kind == "sigma2":
        return sigma ** 2
    if kind == "sigma":
        return sigma
    raise ValueError(f"unknown dsm weight: {kind!r}")


class DiffusionTrainer:
    """Train the epsilon-prediction score net on Train, select on Val."""

    def __init__(
        self,
        cfg: Mapping[str, Any],
        splits: SplitData,
        seed: int,
        device: torch.device,
        dtype: torch.dtype,
        logger=None,
        jacobian_target: Optional[JacobianTarget] = None,
        lambda_j: float = 0.0,
        model: Optional[torch.nn.Module] = None,
        param_groups: Optional[Sequence[Dict[str, Any]]] = None,
        distill_teacher: Optional[Callable[..., Tensor]] = None,
        distill_beta: float = 0.0,
    ):
        self.cfg = cfg
        self.splits = splits
        self.seed = int(seed)
        self.device = device
        self.dtype = dtype
        self.logger = logger
        self.jacobian_target = jacobian_target
        self.lambda_j = float(lambda_j)
        self.distill_teacher = distill_teacher
        self.distill_beta = float(distill_beta)
        self.schedule = VPSchedule.from_config(cfg)

        diffusion_cfg = cfg["diffusion"]
        self.batch_size = int(diffusion_cfg["batch_size"])
        self.steps = int(diffusion_cfg["steps"])
        self.eval_every = int(diffusion_cfg["eval_every"])
        self.grad_clip = float(diffusion_cfg.get("grad_clip", 5.0))
        self.n_eval_batches = int(diffusion_cfg.get("n_eval_batches", 8))
        self.eval_batch_size = int(diffusion_cfg.get("eval_batch_size", self.batch_size))
        self.dsm_weight = str(diffusion_cfg.get("dsm_weight", "one"))
        jac_cfg = diffusion_cfg.get("jacobian", {})
        self.diag_every = int(jac_cfg.get("diag_every", 100))

        self.model = model.to(device) if model is not None else ScoreNet.from_config(cfg).to(device)
        if param_groups is not None:
            self.optimizer = torch.optim.AdamW(
                param_groups, weight_decay=float(diffusion_cfg["weight_decay"])
            )
        else:
            trainable = [p for p in self.model.parameters() if p.requires_grad]
            self.optimizer = torch.optim.AdamW(
                trainable,
                lr=float(diffusion_cfg["lr"]),
                weight_decay=float(diffusion_cfg["weight_decay"]),
            )
        self.rng = np.random.default_rng(self.seed)
        self.gen = torch.Generator(device=device)
        self.gen.manual_seed(self.seed + 997)
        self.val_batches = self._make_val_batches()

    # ------------------------------------------------------------------
    def _sample_noise(self, y: Tensor, generator: Optional[torch.Generator] = None) -> Dict[str, Tensor]:
        batch = y.shape[0]
        gen = generator or self.gen
        k = torch.rand(batch, generator=gen, device=self.device, dtype=self.dtype) * (self.schedule.n_levels - 1)
        alpha, sigma = self.schedule.alpha_sigma(k)
        eps = torch.randn(batch, generator=gen, device=self.device, dtype=self.dtype)
        u = alpha * y + sigma * eps
        return {"k": k, "alpha": alpha, "sigma": sigma, "eps": eps, "u": u}

    def _sample_train_batch(self) -> Dict[str, Tensor]:
        cond, values, target = self.splits.sample_batch(
            "train", self.batch_size, self.rng, self.device, self.dtype
        )
        batch = {"c": cond, "y": values, "target": target}
        batch.update(self._sample_noise(values))
        return batch

    def _make_val_batches(self) -> List[Dict[str, Tensor]]:
        rng = np.random.default_rng(self.seed * 7919 + 29)
        batches: List[Dict[str, Tensor]] = []
        for i in range(self.n_eval_batches):
            cond, values, target = self.splits.sample_batch(
                "val", self.eval_batch_size, rng, self.device, self.dtype
            )
            gen = torch.Generator(device=self.device)
            gen.manual_seed(self.seed * 104729 + i + 1)
            batch = {"c": cond, "y": values, "target": target}
            batch.update(self._sample_noise(values, generator=gen))
            batches.append(batch)
        return batches

    # ------------------------------------------------------------------
    def _loss_parts(self, batch: Dict[str, Tensor], create_graph: bool) -> Dict[str, Tensor]:
        c = batch["c"]
        target = batch["target"]
        u = batch["u"]
        alpha = batch["alpha"]
        sigma = batch["sigma"]
        eps = batch["eps"]
        needs_jac = self.jacobian_target is not None and self.lambda_j > 0.0
        if needs_jac:
            c = c.detach().clone().requires_grad_(True)
        eps_pred = self.model(u, sigma, c, target)
        weight = _dsm_weight(self.dsm_weight, sigma)
        loss_dsm = dsm_loss(eps_pred, eps, weight)
        parts: Dict[str, Tensor] = {"dsm": loss_dsm}
        total = loss_dsm
        score_cache: Optional[Tensor] = None
        if self.distill_teacher is not None and self.distill_beta > 0.0:
            score_cache = -eps_pred / sigma
            teacher_score = self.distill_teacher(u.detach(), c.detach(), target, sigma)
            loss_distill = distillation_loss(score_cache, teacher_score)
            parts["distill"] = loss_distill
            total = total + self.distill_beta * loss_distill
        if needs_jac:
            score = score_cache if score_cache is not None else -eps_pred / sigma
            jac = torch.autograd.grad(score.sum(), c, create_graph=create_graph)[0]
            target_jac = self.jacobian_target(u.detach(), c.detach(), target, alpha, sigma)
            loss_j = jacobian_loss(jac, target_jac.to(device=jac.device, dtype=jac.dtype))
            parts["jacobian"] = loss_j
            total = total + self.lambda_j * loss_j
        parts["total"] = total
        return parts

    def _val_objective(self) -> Dict[str, float]:
        self.model.eval()
        totals, dsms, jacs, distills = [], [], [], []
        for batch in self.val_batches:
            with torch.enable_grad():
                parts = self._loss_parts(batch, create_graph=False)
            totals.append(float(parts["total"]))
            dsms.append(float(parts["dsm"]))
            if "jacobian" in parts:
                jacs.append(float(parts["jacobian"]))
            if "distill" in parts:
                distills.append(float(parts["distill"]))
        self.model.train()
        return {
            "val_total": float(np.mean(totals)),
            "val_dsm": float(np.mean(dsms)),
            "val_jacobian": float(np.mean(jacs)) if jacs else float("nan"),
            "val_distill": float(np.mean(distills)) if distills else float("nan"),
        }

    # ------------------------------------------------------------------
    def _gradient_diagnostics(self, parts: Dict[str, Tensor]) -> Dict[str, Any]:
        params = [p for p in self.model.parameters() if p.requires_grad]
        g_dsm = torch.autograd.grad(parts["dsm"], params, retain_graph=True, allow_unused=True)
        g_j = torch.autograd.grad(
            self.lambda_j * parts["jacobian"], params, retain_graph=True, allow_unused=True
        )

        def _flat(grads) -> Tensor:
            pieces = []
            for grad, param in zip(grads, params):
                if grad is None:
                    pieces.append(torch.zeros_like(param).reshape(-1))
                else:
                    pieces.append(grad.detach().reshape(-1))
            return torch.cat(pieces) if pieces else torch.zeros(1, device=self.device)

        a, b = _flat(g_dsm), _flat(g_j)
        norm_a, norm_b = float(a.norm()), float(b.norm())
        cosine = float((a * b).sum() / (norm_a * norm_b)) if norm_a > 0 and norm_b > 0 else float("nan")
        zero_jac_params = int(sum(1 for g in g_j if g is None or float(g.abs().max()) == 0.0))
        return {
            "grad_norm_dsm": norm_a,
            "grad_norm_jacobian": norm_b,
            "grad_cosine": cosine,
            "params_without_jacobian_grad": zero_jac_params,
            "n_params": len(params),
        }

    def fit(self) -> DiffusionTrainResult:
        history: List[Dict[str, Any]] = []
        diagnostics: List[Dict[str, Any]] = []
        best_val = float("inf")
        best_step = -1
        best_state: Optional[Dict[str, Tensor]] = None
        train_dsm_running = 0.0
        self.model.train()
        needs_jac = self.jacobian_target is not None and self.lambda_j > 0.0
        for step in range(1, self.steps + 1):
            batch = self._sample_train_batch()
            diagnose = needs_jac and self.diag_every > 0 and step % self.diag_every == 0
            parts = self._loss_parts(batch, create_graph=needs_jac)
            self.optimizer.zero_grad()
            if diagnose:
                record = {"step": float(step), **self._gradient_diagnostics(parts)}
                diagnostics.append(record)
                if self.logger is not None:
                    self.logger.info(
                        "[diffusion diag s%d step %d] |g_dsm|=%.3e |g_j|=%.3e cos=%.3f zero_jac_params=%d/%d",
                        self.seed, step, record["grad_norm_dsm"], record["grad_norm_jacobian"],
                        record["grad_cosine"], record["params_without_jacobian_grad"], record["n_params"],
                    )
            parts["total"].backward()
            if self.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            self.optimizer.step()
            train_dsm_running += float(parts["dsm"])

            if step % self.eval_every == 0 or step == self.steps:
                vals = self._val_objective()
                record = {
                    "step": float(step),
                    "train_dsm_mean": train_dsm_running / min(step, self.eval_every),
                    **vals,
                    "best": float(vals["val_total"] < best_val),
                }
                train_dsm_running = 0.0
                history.append(record)
                if self.logger is not None:
                    self.logger.info(
                        "[diffusion s%d] step %d/%d trainDSM=%.4f valDSM=%.4f valTotal=%.4f",
                        self.seed, step, self.steps, record["train_dsm_mean"], vals["val_dsm"], vals["val_total"],
                    )
                if vals["val_total"] < best_val:
                    best_val = vals["val_total"]
                    best_step = step
                    best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
        if best_state is not None:
            self.model.load_state_dict(best_state)
        self.model.eval()
        return DiffusionTrainResult(
            model=self.model,
            best_val=best_val,
            best_step=best_step,
            history=history,
            state_dict=best_state,
            grad_diagnostics=diagnostics,
        )
