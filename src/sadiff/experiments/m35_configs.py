"""M3.5 method registry and configuration helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

from ..config import deep_merge, load_config

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "m35.yaml"


@dataclass(frozen=True)
class MethodSpec:
    method_id: str
    name: str
    family: str                  # baseline | anchor | conditioned | distillation | init | control
    stage: str                   # main | ablation
    needs_teacher: bool
    uses_oracle_target: bool = False
    description: str = ""


MAIN_METHODS: tuple[MethodSpec, ...] = (
    MethodSpec("D0", "NLL-only MDN", "baseline", "main", False,
               description="distribution-fitting baseline; also the single Teacher source"),
    MethodSpec("A", "Standard Diffusion", "baseline", "main", False,
               description="DSM only"),
    MethodSpec("B", "Oracle-JA Diffusion", "baseline", "main", False, uses_oracle_target=True,
               description="DSM + lambda_J L_J with oracle Jacobian (upper bound)"),
    MethodSpec("C", "Non-Oracle-JA Diffusion", "baseline", "main", True,
               description="DSM + lambda_J L_J with frozen MDN Jacobian target"),
    MethodSpec("D1", "Jacobian-aware MDN", "baseline", "main", True,
               description="MDN NLL + lambda_J L_J with frozen MDN Jacobian target"),
    MethodSpec("E", "MDN Anchor + Residual Diffusion", "anchor", "main", True,
               description="s = s_MDN,sigma + residual diffusion"),
    MethodSpec("F", "MDN-conditioned Diffusion", "conditioned", "main", True,
               description="diffusion score conditioned on frozen MDN distribution features"),
    MethodSpec("G", "MDN Score Distillation", "distillation", "main", True,
               description="DSM + beta distillation from frozen MDN noisy score (beta=1)"),
    MethodSpec("H", "MDN Initialization Diffusion", "init", "main", True,
               description="compatible MDN encoder transfer + DSM training"),
)

ABLATION_METHODS: tuple[MethodSpec, ...] = (
    MethodSpec("A0", "MDN Anchor only", "anchor", "ablation", False,
               description="E ablation: anchor-only evaluation (same weights as D0)"),
    MethodSpec("A2", "E + Joint Fine-tuning", "anchor", "ablation", True,
               description="E ablation: joint MDN+residual DSM fine-tuning (500 steps)"),
    MethodSpec("A_wide", "Parameter-matched Diffusion", "control", "ablation", False,
               description="capacity control: wider standard diffusion matching E parameter count"),
    MethodSpec("B2", "F + End-to-end", "conditioned", "ablation", True,
               description="F ablation: MDN unfrozen end-to-end training"),
    MethodSpec("B3", "F w/o original condition", "conditioned", "ablation", True,
               description="F ablation: MDN features only, raw condition removed"),
    MethodSpec("G_beta_0.1", "Distillation beta=0.1", "distillation", "ablation", True,
               description="G ablation: distillation weight 0.1"),
    MethodSpec("G_beta_10", "Distillation beta=10", "distillation", "ablation", True,
               description="G ablation: distillation weight 10"),
    MethodSpec("H_random", "Diffusion random init (C2-0)", "init", "ablation", True,
               description="H ablation: same architecture, random condition encoder, DSM training"),
    MethodSpec("H_init_only", "MDN init only (C2-1)", "init", "ablation", True,
               description="H ablation: transferred encoder without diffusion training (evaluation only)"),
    MethodSpec("H_frozen", "H with frozen encoder (C2-3)", "init", "ablation", True,
               description="H ablation: transferred encoder frozen during DSM training"),
)

ALL_METHODS: tuple[MethodSpec, ...] = MAIN_METHODS + ABLATION_METHODS
_METHOD_INDEX: Dict[str, MethodSpec] = {spec.method_id: spec for spec in ALL_METHODS}


def get_method(method_id: str) -> MethodSpec:
    if method_id not in _METHOD_INDEX:
        raise KeyError(f"unknown M3.5 method {method_id!r}; known: {sorted(_METHOD_INDEX)}")
    return _METHOD_INDEX[method_id]


def methods_for_stage(stage: str) -> List[MethodSpec]:
    if stage == "all":
        return list(ALL_METHODS)
    if stage == "main":
        return list(MAIN_METHODS)
    if stage == "ablations":
        return list(ABLATION_METHODS)
    raise ValueError(f"unknown stage {stage!r}")


def load_m35_config(path: Optional[Path] = None) -> Dict[str, Any]:
    return load_config(path or DEFAULT_CONFIG)


def method_config(cfg: Mapping[str, Any], method: MethodSpec) -> Dict[str, Any]:
    """Resolve a per-method config (currently only eval/reporting metadata differ)."""
    return deep_merge(cfg, {"m35": {"method": method.method_id, "method_name": method.name}})


def seeds_of(cfg: Mapping[str, Any]) -> List[int]:
    m35 = cfg.get("m35", {})
    return [int(s) for s in m35.get("seeds", cfg["run"]["seeds"])]


def families_of(cfg: Mapping[str, Any]) -> List[str]:
    return [str(f) for f in cfg["data"]["families"]]


def apply_smoke_overrides(cfg: Mapping[str, Any]) -> Dict[str, Any]:
    """Shrink every budget for a code-path smoke test (never part of formal results)."""
    smoke = cfg.get("m35", {}).get("smoke", {})
    overrides = {
        "run": {"seeds": [0], "reports_dir": "artifacts/m35_smoke_reports"},
        "teacher": {
            "steps": int(smoke.get("teacher_steps", 60)),
            "eval_every": int(smoke.get("eval_every", 20)),
            "batch_size": int(smoke.get("batch_size", 64)),
            "n_eval_batches": int(smoke.get("n_eval_batches", 2)),
            "eval_batch_size": int(smoke.get("eval_batch_size", 64)),
            "hidden": list(smoke.get("hidden", [32, 32])),
        },
        "diffusion": {
            "steps": int(smoke.get("diffusion_steps", 60)),
            "eval_every": int(smoke.get("eval_every", 20)),
            "batch_size": int(smoke.get("batch_size", 64)),
            "n_eval_batches": int(smoke.get("n_eval_batches", 2)),
            "eval_batch_size": int(smoke.get("eval_batch_size", 64)),
            "hidden": list(smoke.get("hidden", [32, 32])),
            "sigma_features": int(smoke.get("sigma_features", 4)),
            "node_embedding": int(smoke.get("node_embedding", 4)),
        },
        "eval": {
            "n_samples": int(smoke.get("n_samples", 64)),
            "n_probe": int(smoke.get("n_probe", 32)),
        },
        "m35": {
            "seeds": [0],
            "smoke": True,
            "run_root": "artifacts/m35_smoke_runs",
            "results_root": "artifacts/m35_smoke_reports/results/m35",
            "eval": {
                "n_dist_samples": int(smoke.get("n_dist_samples", 16)),
                "n_pf_samples": int(smoke.get("n_pf_samples", 8)),
                "pf_steps": int(smoke.get("pf_steps", 20)),
                "n_region_samples": int(smoke.get("n_region_samples", 64)),
                "n_gap_samples": int(smoke.get("n_gap_samples", 32)),
            },
            "anchor": {"joint_finetune_steps": 20},
        },
    }
    return deep_merge(cfg, overrides)
