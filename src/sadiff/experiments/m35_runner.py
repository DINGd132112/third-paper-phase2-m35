"""M3.5 unified runner: train/evaluate all fusion methods and baselines with full records.

Layout per run (``artifacts/m35_runs/<method>/<dgp>/s<seed>/``):
    config.json, config_sha256.txt, git_commit.txt, seed.json, run_status.json,
    checkpoint.pt, train_log.jsonl, val_metrics.json, test_metrics.json,
    efficiency.json, error.log (failure only).

The runner is resumable: completed runs are skipped unless ``force=True``, and resume
validates the stored config SHA-256 against the current per-family config (stale runs
are re-executed rather than silently reused). Every failure is recorded (never
silently skipped). Test metrics are produced only by the evaluation phase, after
training, with ``allow_test=True``.
"""

from __future__ import annotations

import copy
import json
import math
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

from ..config import config_hash, deep_merge
from ..data import DGPParams, Oracle, SyntheticDGP, build_splits
from ..evaluation.evaluate import compute_informative_levels
from ..evaluation.evaluate_efficiency import efficiency_metrics
from ..evaluation.evaluate_hybrid import evaluate_model
from ..log_utils import get_logger
from ..models.base import ScoreModel
from ..models.diffusion_score import DiffusionScoreModel
from ..models.mdn import MDN
from ..models.noisy_mdn_score import NoisyMDNScore
from ..models.schedule import VPSchedule
from ..models.score_net import ScoreNet
from ..reproducibility import (
    config_hash as _config_hash,
    git_state,
    resolve_device,
    resolve_dtype,
    seed_everything,
    write_json,
)
from ..targets import OracleJacobianTarget, TeacherJacobianTarget
from ..trainers import (
    AnchorResidualTrainer,
    ConditionedDiffusionTrainer,
    DiffusionTrainer,
    DistillationTrainer,
    MDNInitTrainer,
    TeacherTrainer,
    build_init_model,
    joint_finetune,
)
from .m35_configs import (
    MethodSpec,
    families_of,
    get_method,
    methods_for_stage,
    seeds_of,
)
from .m35_registry import (
    count_parameters,
    count_trainable,
    f_trainable_parameter_target,
    param_matched_hidden_width,
)

TRAIN_LOG_NAME = "train_log.jsonl"
PARAM_MATCH_TOLERANCE = 0.05


def _write_jsonl(path: Path, records: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, default=_json_default) + "\n")


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy().tolist()
    raise TypeError(f"not JSON serialisable: {type(value)}")


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[4]


class M35Runner:
    """Orchestrate the full M3.5 method x DGP x seed matrix with resume/failure handling."""

    def __init__(
        self,
        cfg: Mapping[str, Any],
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
        logger=None,
        resume: bool = True,
        force: bool = False,
        smoke: bool = False,
    ):
        self.cfg = cfg
        self.device = device or resolve_device(str(cfg["run"]["device"]))
        self.dtype = dtype or resolve_dtype(str(cfg["run"]["dtype"]))
        self.logger = logger or get_logger()
        self.resume = bool(resume)
        self.force = bool(force)
        self.smoke = bool(smoke)
        self.schedule = VPSchedule.from_config(cfg)
        self.run_root = Path(str(cfg["m35"]["run_root"]))
        self.results_root = Path(str(cfg["run"]["reports_dir"])) / "results" / "m35"
        self.results_root.mkdir(parents=True, exist_ok=True)
        self._data_cache: Dict[Tuple[str, int], Tuple[Dict[str, Any], Any, Any, Any, Dict[str, Any]]] = {}
        self._mask_cache: Dict[Tuple[str, int], Dict[str, Any]] = {}
        self._config_hashes: Dict[Tuple[str, int], str] = {}
        self._git = git_state(_repo_root())
        self._tables: Dict[str, List[Dict[str, int]]] = {}

    # ------------------------------------------------------------------
    # paths / IO
    # ------------------------------------------------------------------
    def run_dir(self, method: str, dgp: str, seed: int) -> Path:
        return self.run_root / method / dgp / f"s{seed}"

    def status_path(self, method: str, dgp: str, seed: int) -> Path:
        return self.run_dir(method, dgp, seed) / "run_status.json"

    def _read_status(self, method: str, dgp: str, seed: int) -> Optional[Dict[str, Any]]:
        path = self.status_path(method, dgp, seed)
        if not path.exists():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return None

    def _checkpoint_path(self, method: str, dgp: str, seed: int) -> Path:
        return self.run_dir(method, dgp, seed) / "checkpoint.pt"

    def _is_done(self, method: str, dgp: str, seed: int) -> bool:
        status = self._read_status(method, dgp, seed)
        checkpoint = self._checkpoint_path(method, dgp, seed)
        if not (status and status.get("status") == "completed" and checkpoint.exists()):
            return False
        try:
            payload = torch.load(checkpoint, map_location="cpu")
        except Exception:
            return False
        expected = status.get("config_sha256")
        stored = payload.get("config_sha256")
        # compare against the *current* per-family config, not just the run's own status
        current = self._config_hashes.get((dgp, seed))
        reference = current if current is not None else expected
        if stored is not None and reference is not None and stored != reference:
            self.logger.warning("stale run %s/%s/s%d: config hash %s != current %s",
                                method, dgp, seed, stored, reference)
            return False
        return True

    # ------------------------------------------------------------------
    # data / teacher
    # ------------------------------------------------------------------
    def _prepare_data(self, family: str, seed: int):
        key = (family, seed)
        if key not in self._data_cache:
            family_cfg = deep_merge(self.cfg, {"data": {"family": family}})
            self._config_hashes[key] = _config_hash(family_cfg)
            seed_everything(seed)
            dgp = SyntheticDGP(DGPParams.from_config(family_cfg["data"]))
            splits = build_splits(dgp, family_cfg["data"], seed=seed)
            oracle = Oracle(dgp, splits.standardizer, dtype=self.dtype, device=self.device)
            # informative mask is computed per (family, seed) from Val + Oracle (frozen M3 rule)
            if key not in self._mask_cache:
                self._mask_cache[key] = compute_informative_levels(oracle, splits, self.schedule, family_cfg)
            mask = self._mask_cache[key]
            self._data_cache[key] = (family_cfg, splits, oracle, mask, family_cfg)
        return self._data_cache[key]

    def _base_payload(self, method: str, family: str, seed: int, family_cfg: Mapping[str, Any]) -> Dict[str, Any]:
        return {
            "method": method, "family": family, "seed": int(seed),
            "config_sha256": _config_hash(family_cfg),
            "git_commit": self._git.get("commit", ""),
            "git_dirty": self._git.get("dirty", ""),
        }

    def _ensure_teacher(self, family_cfg: Mapping[str, Any], splits, oracle, mask: Mapping[str, Any],
                        seed: int, family: str) -> Tuple[MDN, Dict[str, Any]]:
        checkpoint = self._checkpoint_path("D0", family, seed)
        if self.resume and not self.force and self._is_done("D0", family, seed):
            payload = torch.load(checkpoint, map_location=self.device)
            model = MDN.from_config(family_cfg).to(self.device)
            model.load_state_dict(payload["model_state"])
            model.eval()
            return model, payload
        # train a fresh data-driven MDN teacher (Train only, Val checkpoint selection)
        seed_everything(seed)
        started = time.perf_counter()
        trainer = TeacherTrainer(family_cfg, splits, seed, self.device, self.dtype, logger=self.logger)
        result = trainer.fit()
        train_time = time.perf_counter() - started
        teacher_cfg = family_cfg["teacher"]
        payload = self._base_payload("D0", family, seed, family_cfg)
        payload.update({
            "model_state": result.state_dict,
            "best_val": float(result.best_val), "best_step": int(result.best_step),
            "train_time_sec": float(train_time),
            "updates": int(teacher_cfg["steps"]),
            "batch_size": int(teacher_cfg["batch_size"]),
            "lr": float(teacher_cfg["lr"]),
        })
        self._record(
            method="D0", family=family, seed=seed, family_cfg=family_cfg,
            score_model=NoisyMDNScore(result.model),
            checkpoint_state=payload, history=result.history,
            train_time_sec=train_time,
            extra={"kind": "analytic_mdn", "note": "teacher; also D0 baseline"},
            oracle=oracle, splits=splits, mask=mask, teacher_payload=payload,
        )
        return result.model, payload

    # ------------------------------------------------------------------
    # evaluation / record
    # ------------------------------------------------------------------
    def _evaluate(self, score_model: ScoreModel, oracle, splits, family_cfg, mask, family: str,
                  reference_score_model: Optional[ScoreModel] = None) -> Dict[str, Any]:
        started = time.perf_counter()
        evaluation = evaluate_model(
            score_model, oracle, splits, self.schedule, family_cfg,
            split="test", informative_mask=mask["mask"],
            device=self.device, dtype=self.dtype, allow_test=True,
            include_distribution=True, include_regions=(family == "mixture"),
            reference_model=reference_score_model,
        )
        evaluation["eval_time_sec"] = round(time.perf_counter() - started, 3)
        return evaluation

    def _budget(self, method: str, family_cfg: Mapping[str, Any], extra: Mapping[str, Any],
                teacher_payload: Mapping[str, Any]) -> Dict[str, Any]:
        diffusion_cfg = family_cfg["diffusion"]
        teacher_cfg = family_cfg["teacher"]
        spec = get_method(method)
        if method in ("D0", "A0", "D1"):
            updates = int(teacher_cfg["steps"])
            batch = int(teacher_cfg["batch_size"])
            lr = float(teacher_cfg["lr"])
        elif method == "A2":
            updates = int(extra.get("joint_finetune_steps", 0))
            batch = int(diffusion_cfg["batch_size"])
            lr = float(diffusion_cfg["lr"])
        elif method == "H_init_only":
            updates = 0
            batch = int(diffusion_cfg["batch_size"])
            lr = float(diffusion_cfg["lr"])
        else:
            updates = int(diffusion_cfg["steps"])
            batch = int(diffusion_cfg["batch_size"])
            lr = float(diffusion_cfg["lr"])
        teacher_time = float(teacher_payload.get("train_time_sec", 0.0)) if spec.needs_teacher else 0.0
        if method == "D0":
            teacher_time = 0.0   # its own training is the teacher cost
        return {
            "updates": updates,
            "batch_size": batch,
            "lr": lr,
            "observed_samples": updates * batch,
            "noise_schedule": f"VP K={int(family_cfg['schedule']['n_levels'])}",
            "teacher_train_time_sec": round(teacher_time, 3),
        }

    def _record(
        self,
        method: str,
        family: str,
        seed: int,
        family_cfg: Mapping[str, Any],
        score_model: ScoreModel,
        checkpoint_state: Mapping[str, Any],
        history: Sequence[Mapping[str, Any]],
        train_time_sec: float,
        extra: Optional[Mapping[str, Any]] = None,
        oracle=None,
        splits=None,
        mask=None,
        teacher_payload: Optional[Mapping[str, Any]] = None,
        reference_score_model: Optional[ScoreModel] = None,
    ) -> Dict[str, Any]:
        run_dir = self.run_dir(method, family, seed)
        run_dir.mkdir(parents=True, exist_ok=True)
        started = time.time()
        extra_dict = dict(extra or {})
        write_json(run_dir / "config.json", {k: v for k, v in family_cfg.items() if not str(k).startswith("_")})
        config_sha = _config_hash(family_cfg)
        (run_dir / "config_sha256.txt").write_text(config_sha, encoding="utf-8")
        (run_dir / "git_commit.txt").write_text(
            f"commit={self._git.get('commit', '')}\nbranch={self._git.get('branch', '')}\n"
            f"dirty={self._git.get('dirty', '')}\n",
            encoding="utf-8",
        )
        write_json(run_dir / "seed.json", {"seed": int(seed), "family": family, "method": method,
                                           "split_seeds": getattr(splits, "seeds", None)})
        payload = dict(checkpoint_state)
        payload.setdefault("config_sha256", config_sha)
        payload.setdefault("git_commit", self._git.get("commit", ""))
        torch.save(payload, self._checkpoint_path(method, family, seed))
        _write_jsonl(run_dir / TRAIN_LOG_NAME, history)

        evaluation: Dict[str, Any] = {}
        if oracle is not None and splits is not None and mask is not None:
            try:
                evaluation = self._evaluate(score_model, oracle, splits, family_cfg, mask, family,
                                            reference_score_model=reference_score_model)
            except Exception:
                error_text = traceback.format_exc()
                (run_dir / "error.log").write_text(error_text, encoding="utf-8")
                write_json(run_dir / "run_status.json", {
                    "status": "failed", "method": method, "family": family, "seed": int(seed),
                    "stage": get_method(method).stage, "error": "evaluation failed",
                    "started_at": started, "finished_at": time.time(),
                    "config_sha256": config_sha,
                })
                raise
        validation = {
            "best_val": float(payload.get("best_val", float("nan"))),
            "best_step": int(payload.get("best_step", -1)),
            "history": list(history),
        }
        write_json(run_dir / "val_metrics.json", validation)
        write_json(run_dir / "test_metrics.json", evaluation)
        efficiency = {}
        try:
            efficiency = efficiency_metrics(score_model, family_cfg, self.device, self.dtype)
        except Exception:
            efficiency = {"error": traceback.format_exc()}
        budget = self._budget(method, family_cfg, extra_dict, teacher_payload or payload)
        params_total = count_parameters(score_model)
        params_trainable = count_trainable(score_model)
        if params_trainable == 0 and hasattr(score_model, "mdn"):
            # analytic MDN arms (D0/A0/D1): the MDN itself is the trained model
            params_trainable = count_parameters(score_model.mdn)
        budget.update({
            "train_time_sec": round(float(train_time_sec), 3),
            "eval_time_sec": evaluation.get("eval_time_sec", float("nan")),
            "total_train_time_sec": round(float(train_time_sec) + float(budget["teacher_train_time_sec"]), 3),
            "params_total": params_total,
            "params_trainable": params_trainable,
            "checkpoint_mb": self._checkpoint_path(method, family, seed).stat().st_size / (1024 ** 2),
        })
        efficiency.update({"budget": budget, "extra": extra_dict})
        write_json(run_dir / "efficiency.json", efficiency)
        status = {
            "status": "completed", "method": method, "family": family, "seed": int(seed),
            "stage": get_method(method).stage, "config_sha256": config_sha,
            "git_commit": self._git.get("commit", ""),
            "started_at": started, "finished_at": time.time(),
        }
        write_json(run_dir / "run_status.json", status)
        return {"method": method, "family": family, "seed": seed, "evaluation": evaluation,
                "efficiency": efficiency, "validation": validation}

    # ------------------------------------------------------------------
    # method dispatch
    # ------------------------------------------------------------------
    def _execute(self, spec: MethodSpec, family_cfg, splits, oracle, mask, family: str, seed: int,
                 teacher: MDN, teacher_payload: Mapping[str, Any]
                 ) -> Tuple[ScoreModel, Dict[str, Any], Sequence[Mapping[str, Any]], float, Dict[str, Any]]:
        """Train one method; return (score_model, checkpoint_state, history, train_time, extra)."""
        method = spec.method_id
        seed_everything(seed)
        started = time.perf_counter()
        extra: Dict[str, Any] = {}
        history: List[Dict[str, Any]] = []
        checkpoint = self._base_payload(method, family, seed, family_cfg)
        lambda_j = float(family_cfg["m35"]["lambda_j"])
        anchor_cfg = family_cfg.get("m35", {}).get("anchor", {})

        if method in ("D0", "A0"):
            model = MDN.from_config(family_cfg).to(self.device)
            model.load_state_dict(teacher_payload["model_state"])
            model.eval()
            checkpoint.update({
                "model_state": teacher_payload["model_state"],
                "best_val": float(teacher_payload.get("best_val", float("nan"))),
                "best_step": int(teacher_payload.get("best_step", -1)),
                "note": "reuses trained D0 teacher weights" if method == "A0" else "teacher",
            })
            extra["kind"] = "analytic_mdn"
            return NoisyMDNScore(model), checkpoint, history, 0.0, extra

        if method == "A":
            trainer = DiffusionTrainer(family_cfg, splits, seed, self.device, self.dtype, logger=self.logger)
        elif method == "B":
            trainer = DiffusionTrainer(family_cfg, splits, seed, self.device, self.dtype, logger=self.logger,
                                       jacobian_target=OracleJacobianTarget(oracle), lambda_j=lambda_j)
        elif method == "C":
            trainer = DiffusionTrainer(family_cfg, splits, seed, self.device, self.dtype, logger=self.logger,
                                       jacobian_target=TeacherJacobianTarget(teacher), lambda_j=lambda_j)
        elif method == "D1":
            trainer = TeacherTrainer(family_cfg, splits, seed, self.device, self.dtype, logger=self.logger,
                                     jacobian_target=TeacherJacobianTarget(teacher), lambda_j=lambda_j)
        elif method == "E":
            trainer = AnchorResidualTrainer(family_cfg, splits, seed, self.device, self.dtype,
                                            logger=self.logger, anchor_mdn=teacher)
        elif method in ("F", "B2", "B3"):
            mdn_for_model = copy.deepcopy(teacher) if method == "B2" else teacher
            trainer = ConditionedDiffusionTrainer(
                family_cfg, splits, seed, self.device, self.dtype, logger=self.logger, mdn=mdn_for_model,
                use_original_condition=(method != "B3"),
                end_to_end=(method == "B2"),
            )
        elif method in ("G", "G_beta_0.1", "G_beta_10"):
            beta = {"G": 1.0, "G_beta_0.1": 0.1, "G_beta_10": 10.0}[method]
            trainer = DistillationTrainer(family_cfg, splits, seed, self.device, self.dtype,
                                          logger=self.logger, teacher_mdn=teacher, beta=beta)
            extra.update({"beta": beta, "reference_score_model": NoisyMDNScore(teacher)})
        elif method in ("H", "H_random", "H_frozen"):
            trainer = MDNInitTrainer(family_cfg, splits, seed, self.device, self.dtype, logger=self.logger,
                                     mdn=teacher, transfer=(method != "H_random"),
                                     freeze_encoder=(method == "H_frozen"))
        elif method == "A_wide":
            target = f_trainable_parameter_target(family_cfg, teacher)
            width, matched, table = param_matched_hidden_width(family_cfg, target, teacher)
            self._tables[method] = table
            gap = abs(matched - target) / max(target, 1)
            if gap > PARAM_MATCH_TOLERANCE:
                raise RuntimeError(
                    f"A_wide cannot match F trainable params within {PARAM_MATCH_TOLERANCE:.0%}: "
                    f"width={width} matched={matched} target={target} gap={gap:.3f}"
                )
            net = ScoreNet(
                n_nodes=int(family_cfg["data"]["n_nodes"]), hidden=(width, width),
                sigma_features=int(family_cfg["diffusion"]["sigma_features"]),
                node_embedding=int(family_cfg["diffusion"]["node_embedding"]),
                activation=str(family_cfg["diffusion"].get("activation", "silu")),
            )
            trainer = DiffusionTrainer(family_cfg, splits, seed, self.device, self.dtype,
                                       logger=self.logger, model=net)
            extra.update({"matched_target_trainable": int(target), "matched_trainable": int(matched),
                          "attention_width": int(width), "parameter_table": table,
                          "match_gap": float(gap)})
        elif method == "H_init_only":
            model, report = build_init_model(family_cfg, teacher, transfer=True)
            model.to(self.device)
            checkpoint.update({"model_state": model.state_dict(), "best_val": float("nan"), "best_step": 0})
            extra.update({"kind": "init_only", "transfer_report": report})
            helper = DiffusionTrainer(family_cfg, splits, seed, self.device, self.dtype, model=model)
            val = helper._val_objective()
            extra["initial_val_dsm"] = float(val.get("val_dsm", float("nan")))
            train_time = time.perf_counter() - started
            return model, checkpoint, history, train_time, extra
        elif method == "A2":
            e_ckpt = self.run_dir("E", family, seed) / "checkpoint.pt"
            if not e_ckpt.exists():
                raise FileNotFoundError(f"A2 requires a completed E run: {e_ckpt}")
            payload = torch.load(e_ckpt, map_location=self.device)
            from ..models.hybrid_anchor_residual import HybridAnchorResidual
            # A2 mutates the anchor: use a private copy so the D0 teacher stays frozen
            anchor_copy = copy.deepcopy(teacher)
            hybrid = HybridAnchorResidual(anchor=anchor_copy, residual=ScoreNet.from_config(family_cfg))
            hybrid.load_state_dict(payload["model_state"])
            result = joint_finetune(hybrid, family_cfg, splits, seed, self.device, self.dtype,
                                    logger=self.logger)
            history = result.history
            checkpoint.update({"model_state": result.model.state_dict(),
                               "best_val": float(result.best_val), "best_step": int(result.best_step)})
            extra.update({"kind": "hybrid_joint_finetune", "from_checkpoint": str(e_ckpt),
                          "joint_finetune_steps": int(anchor_cfg.get("joint_finetune_steps", 500))})
            train_time = time.perf_counter() - started
            return result.model, checkpoint, history, train_time, extra
        else:
            raise KeyError(f"unhandled method {method}")

        result = trainer.fit()
        history = result.history
        if method in ("A", "B", "C", "A_wide", "G", "G_beta_0.1", "G_beta_10"):
            score_model = DiffusionScoreModel(result.model)
        elif method == "D1":
            score_model = NoisyMDNScore(result.model)
        else:
            score_model = result.model  # HybridAnchorResidual / MDNConditionedScoreNet / EncoderConditionedScoreNet
        checkpoint.update({"model_state": result.state_dict,
                           "best_val": float(result.best_val), "best_step": int(result.best_step)})
        if method in ("H", "H_random", "H_frozen"):
            extra.update({"transfer_report": trainer.transfer_report,
                          "freeze_encoder": bool(getattr(trainer, "freeze_encoder", False))})
        if method in ("F", "B2", "B3"):
            extra.update({"use_original_condition": method != "B3", "end_to_end": method == "B2"})
        train_time = time.perf_counter() - started
        return score_model, checkpoint, history, train_time, extra

    # ------------------------------------------------------------------
    # main loop
    # ------------------------------------------------------------------
    def run(self, methods: Optional[Sequence[str]] = None, dgps: Optional[Sequence[str]] = None,
            seeds: Optional[Sequence[int]] = None, stage: str = "main") -> Dict[str, Any]:
        specs = ([get_method(m) for m in methods] if methods else methods_for_stage(stage))
        dgps = list(dgps or families_of(self.cfg))
        seeds = list(seeds or seeds_of(self.cfg))
        completed, failed, skipped = [], [], []
        self.logger.info("M3.5 run: stage=%s methods=%s dgps=%s seeds=%s device=%s smoke=%s",
                         stage, [s.method_id for s in specs], dgps, seeds, self.device, self.smoke)
        for family in dgps:
            for seed in seeds:
                family_cfg, splits, oracle, mask, _ = self._prepare_data(family, seed)
                try:
                    teacher, teacher_payload = self._ensure_teacher(family_cfg, splits, oracle, mask, seed, family)
                except Exception:
                    error_text = traceback.format_exc()
                    failed.append({"method": "D0", "family": family, "seed": seed, "error": "teacher setup failed"})
                    run_dir = self.run_dir("D0", family, seed)
                    run_dir.mkdir(parents=True, exist_ok=True)
                    (run_dir / "error.log").write_text(error_text, encoding="utf-8")
                    write_json(run_dir / "run_status.json", {
                        "status": "failed", "method": "D0", "family": family, "seed": int(seed),
                        "stage": "main", "error": "teacher setup failed", "finished_at": time.time(),
                    })
                    self.logger.error("teacher setup failed for %s s%d:\n%s", family, seed, error_text)
                    continue
                for spec in specs:
                    method = spec.method_id
                    if method == "D0" and self._is_done("D0", family, seed):
                        skipped.append({"method": method, "family": family, "seed": seed})
                        continue
                    if self.resume and not self.force and self._is_done(method, family, seed):
                        skipped.append({"method": method, "family": family, "seed": seed})
                        continue
                    if method == "A2" and not self._is_done("E", family, seed):
                        error = "requires completed E run"
                        self.logger.error("A2 failed: %s for %s s%d", error, family, seed)
                        failed.append({"method": method, "family": family, "seed": seed, "error": error})
                        run_dir = self.run_dir(method, family, seed)
                        run_dir.mkdir(parents=True, exist_ok=True)
                        write_json(run_dir / "run_status.json", {
                            "status": "failed", "method": method, "family": family, "seed": seed,
                            "stage": spec.stage, "error": error, "finished_at": time.time(),
                        })
                        continue
                    run_dir = self.run_dir(method, family, seed)
                    run_dir.mkdir(parents=True, exist_ok=True)
                    write_json(run_dir / "run_status.json", {
                        "status": "running", "method": method, "family": family, "seed": seed,
                        "stage": spec.stage, "started_at": time.time(),
                    })
                    try:
                        score_model, checkpoint, history, train_time, extra = self._execute(
                            spec, family_cfg, splits, oracle, mask, family, seed, teacher, teacher_payload
                        )
                        reference_model = extra.pop("reference_score_model", None)
                        self._record(
                            method=method, family=family, seed=seed, family_cfg=family_cfg,
                            score_model=score_model, checkpoint_state=checkpoint, history=history,
                            train_time_sec=train_time, extra=extra, oracle=oracle, splits=splits, mask=mask,
                            teacher_payload=teacher_payload, reference_score_model=reference_model,
                        )
                        completed.append({"method": method, "family": family, "seed": seed})
                        metrics = self._read_test_metrics(method, family, seed)
                        overall = metrics.get("jacobian", {}).get("overall", {})
                        distribution = metrics.get("distribution", {})
                        self.logger.info(
                            "[m3.5 %s %s s%d] crossP=%.4f NRMSE=%.4f AUROC=%.3f crps=%.4f train=%.1fs",
                            method, family, seed, overall.get("cross_pearson", float("nan")),
                            overall.get("cross_nrmse", float("nan")),
                            metrics.get("jacobian", {}).get("detection", {}).get("auroc", float("nan")),
                            distribution.get("crps", float("nan")), train_time,
                        )
                    except Exception:
                        error_text = traceback.format_exc()
                        (run_dir / "error.log").write_text(error_text, encoding="utf-8")
                        write_json(run_dir / "run_status.json", {
                            "status": "failed", "method": method, "family": family, "seed": seed,
                            "stage": spec.stage, "error": error_text.strip().splitlines()[-1],
                            "finished_at": time.time(),
                        })
                        self.logger.error("run failed %s %s s%d:\n%s", method, family, seed, error_text)
                        failed.append({"method": method, "family": family, "seed": seed})
        summary = {"stage": stage, "completed": len(completed), "failed": len(failed),
                   "skipped": len(skipped), "completed_runs": completed, "failed_runs": failed,
                   "skipped_runs": skipped,
                   "config_sha256": config_hash(self.cfg),
                   "git_commit": self._git.get("commit", ""),
                   "finished_at": time.time()}
        if self.smoke:
            write_json(self.results_root / "run_manifest_smoke.json", summary)
        else:
            # keep per-stage manifests and a combined view (main + ablations are separate runs)
            write_json(self.results_root / f"run_manifest_{stage}.json", summary)
            manifest_path = self.results_root / "run_manifest.json"
            existing: Dict[str, Any] = {}
            if manifest_path.exists():
                try:
                    existing = json.loads(manifest_path.read_text(encoding="utf-8"))
                except Exception:
                    existing = {}
            stages = dict(existing.get("stages", {}))
            stages[stage] = summary
            stage_completed = sum(int(item.get("completed", 0)) for item in stages.values())
            stage_skipped = sum(int(item.get("skipped", 0)) for item in stages.values())
            stage_failed = sum(int(item.get("failed", 0)) for item in stages.values())
            combined = {
                "stages": stages,
                # per-process counters (sum over stages)
                "stage_completed": stage_completed,
                "stage_skipped": stage_skipped,
                "stage_failed": stage_failed,
                # record-level counters: skipped runs are already-completed records (e.g. D0 teacher
                # reuse across stages), so they are part of records_completed
                "records_completed": stage_completed + stage_skipped,
                "records_failed": stage_failed,
                "records_total": stage_completed + stage_skipped + stage_failed,
                "records_note": "skipped = previously completed records reused (D0/teacher); "
                                "records_completed includes them",
                "config_sha256": config_hash(self.cfg),
                "git_commit": self._git.get("commit", ""),
                "finished_at": time.time(),
            }
            write_json(manifest_path, combined)
        self.logger.info("M3.5 run finished: completed=%d failed=%d skipped=%d",
                         len(completed), len(failed), len(skipped))
        return summary

    def _read_test_metrics(self, method: str, family: str, seed: int) -> Dict[str, Any]:
        path = self.run_dir(method, family, seed) / "test_metrics.json"
        if not path.exists():
            return {}
        return json.loads(path.read_text(encoding="utf-8"))


def run(
    cfg: Mapping[str, Any],
    methods: Optional[Sequence[str]] = None,
    dgps: Optional[Sequence[str]] = None,
    seeds: Optional[Sequence[int]] = None,
    stage: str = "main",
    smoke: bool = False,
    force: bool = False,
    resume: bool = True,
    device_name: Optional[str] = None,
    logger=None,
) -> Dict[str, Any]:
    logger = logger or get_logger(log_path=None)
    device = resolve_device(device_name or str(cfg["run"]["device"]))
    dtype = resolve_dtype(str(cfg["run"]["dtype"]))
    runner = M35Runner(cfg, device=device, dtype=dtype, logger=logger,
                       resume=resume, force=force, smoke=smoke)
    return runner.run(methods=methods, dgps=dgps, seeds=seeds, stage=stage)
