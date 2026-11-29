"""MDN teacher trainer (M1), with optional Jacobian-aware term for arm D (M3).

Checkpoint selection uses the **Validation** split only (fixed validation batches
generated once from the run seed). Test data is never touched.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

import numpy as np
import torch
from torch import Tensor

from ..data.splits import SplitData
from ..losses.jacobian import jacobian_loss
from ..losses.nll import mixture_nll_loss
from ..models.mdn import MDN, teacher_noised_score
from ..models.schedule import VPSchedule

JacobianTarget = Callable[[Tensor, Tensor, Tensor, Tensor, Tensor], Tensor]


@dataclass
class TeacherTrainResult:
    model: MDN
    best_val: float
    best_step: int
    history: List[Dict[str, float]] = field(default_factory=list)
    state_dict: Optional[Dict[str, Tensor]] = None


class TeacherTrainer:
    """Train an MDN teacher on Train, select on Val."""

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
    ):
        self.cfg = cfg
        self.splits = splits
        self.seed = int(seed)
        self.device = device
        self.dtype = dtype
        self.logger = logger
        self.jacobian_target = jacobian_target
        self.lambda_j = float(lambda_j)
        self.schedule = VPSchedule.from_config(cfg)

        teacher_cfg = cfg["teacher"]
        self.batch_size = int(teacher_cfg["batch_size"])
        self.steps = int(teacher_cfg["steps"])
        self.eval_every = int(teacher_cfg["eval_every"])
        self.grad_clip = float(teacher_cfg.get("grad_clip", 5.0))
        self.n_eval_batches = int(teacher_cfg.get("n_eval_batches", 8))
        self.eval_batch_size = int(teacher_cfg.get("eval_batch_size", self.batch_size))

        self.model = MDN.from_config(cfg).to(device)
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=float(teacher_cfg["lr"]),
            weight_decay=float(teacher_cfg["weight_decay"]),
        )
        self.rng = np.random.default_rng(self.seed)
        self.gen = torch.Generator(device=device)
        self.gen.manual_seed(self.seed + 991)
        self.val_batches = self._make_val_batches()

    # ------------------------------------------------------------------
    def _make_val_batches(self) -> List[Dict[str, Tensor]]:
        rng = np.random.default_rng(self.seed * 7919 + 17)
        batches: List[Dict[str, Tensor]] = []
        for i in range(self.n_eval_batches):
            cond, values, target = self.splits.sample_batch(
                "val", self.eval_batch_size, rng, self.device, self.dtype
            )
            batches.append({"c": cond, "y": values, "target": target})
        return batches

    def _sample_train_batch(self) -> Dict[str, Tensor]:
        cond, values, target = self.splits.sample_batch(
            "train", self.batch_size, self.rng, self.device, self.dtype
        )
        return {"c": cond, "y": values, "target": target}

    def _sample_noise(self, y: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        batch = y.shape[0]
        k = torch.rand(batch, generator=self.gen, device=self.device, dtype=self.dtype) * (self.schedule.n_levels - 1)
        alpha, sigma = self.schedule.alpha_sigma(k)
        eps = torch.randn(batch, generator=self.gen, device=self.device, dtype=self.dtype)
        return alpha.detach(), sigma.detach(), eps

    # ------------------------------------------------------------------
    def _loss_parts(self, batch: Dict[str, Tensor], create_jacobian_graph: bool) -> Dict[str, Tensor]:
        c = batch["c"]
        target = batch["target"]
        y = batch["y"]
        needs_jac = self.jacobian_target is not None and self.lambda_j > 0.0
        if needs_jac:
            c = c.detach().clone().requires_grad_(True)
        log_pi, mu, log_scale = self.model(c, target)
        nll = mixture_nll_loss(log_pi, mu, log_scale, y)
        parts: Dict[str, Tensor] = {"nll": nll}
        total = nll
        if needs_jac:
            alpha, sigma, eps = self._sample_noise(y)
            u = alpha * y + sigma * eps
            score = teacher_noised_score(self.model, c, target, u, alpha, sigma)
            jac = torch.autograd.grad(score.sum(), c, create_graph=create_jacobian_graph)[0]
            target_jac = self.jacobian_target(u.detach(), c.detach(), target, alpha, sigma)
            loss_j = jacobian_loss(jac, target_jac.to(device=jac.device, dtype=jac.dtype))
            parts["jacobian"] = loss_j
            total = total + self.lambda_j * loss_j
        parts["total"] = total
        return parts

    def _val_objective(self) -> Dict[str, float]:
        self.model.eval()
        totals, nlls, jacs = [], [], []
        for batch in self.val_batches:
            parts = self._loss_parts(batch, create_jacobian_graph=False)
            totals.append(float(parts["total"]))
            nlls.append(float(parts["nll"]))
            if "jacobian" in parts:
                jacs.append(float(parts["jacobian"]))
        self.model.train()
        return {
            "val_total": float(np.mean(totals)),
            "val_nll": float(np.mean(nlls)),
            "val_jacobian": float(np.mean(jacs)) if jacs else float("nan"),
        }

    # ------------------------------------------------------------------
    def fit(self) -> TeacherTrainResult:
        history: List[Dict[str, float]] = []
        best_val = float("inf")
        best_step = -1
        best_state: Optional[Dict[str, Tensor]] = None
        train_nll_running = 0.0
        self.model.train()
        for step in range(1, self.steps + 1):
            batch = self._sample_train_batch()
            parts = self._loss_parts(batch, create_jacobian_graph=True)
            self.optimizer.zero_grad()
            parts["total"].backward()
            if self.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            self.optimizer.step()
            train_nll_running += float(parts["nll"])

            if step % self.eval_every == 0 or step == self.steps:
                vals = self._val_objective()
                record = {
                    "step": float(step),
                    "train_nll_mean": train_nll_running / min(step, self.eval_every),
                    **vals,
                    "best": float(vals["val_total"] < best_val),
                }
                train_nll_running = 0.0
                history.append(record)
                if self.logger is not None:
                    self.logger.info(
                        "[teacher s%d] step %d/%d trainNLL=%.4f valNLL=%.4f valTotal=%.4f",
                        self.seed, step, self.steps,
                        record["train_nll_mean"], vals["val_nll"], vals["val_total"],
                    )
                if vals["val_total"] < best_val:
                    best_val = vals["val_total"]
                    best_step = step
                    best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
        if best_state is not None:
            self.model.load_state_dict(best_state)
        self.model.eval()
        return TeacherTrainResult(
            model=self.model,
            best_val=best_val,
            best_step=best_step,
            history=history,
            state_dict=best_state,
        )
