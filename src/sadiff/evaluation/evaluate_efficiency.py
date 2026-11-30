"""Efficiency metrics for M3.5 (parameters / FLOPs / latency / memory / checkpoint size)."""

from __future__ import annotations

import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

import torch
from torch import Tensor

from ..models.base import ScoreModel


def _count_params(module: torch.nn.Module):
    total = int(sum(p.numel() for p in module.parameters()))
    trainable = int(sum(p.numel() for p in module.parameters() if p.requires_grad))
    return total, trainable


def _flops_per_forward(model: ScoreModel, cfg: Mapping[str, Any], device, dtype) -> float:
    n_nodes = int(cfg["data"]["n_nodes"])
    batch = 64
    u = torch.randn(batch, device=device, dtype=dtype)
    c = torch.randn(batch, n_nodes, device=device, dtype=dtype)
    target = torch.randint(0, n_nodes, (batch,), device=device)
    sigma = torch.full((batch,), 0.7, device=device, dtype=dtype)
    try:
        from torch.utils.flop_counter import FlopCounterMode
    except Exception:
        return float("nan")
    try:
        with FlopCounterMode(display=False) as counter:
            with torch.no_grad():
                model.score(u, c, target, sigma)
        return float(counter.get_total_flops()) / batch
    except Exception:
        return float("nan")


def efficiency_metrics(
    model: ScoreModel,
    cfg: Mapping[str, Any],
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
    n_warmup: int = 5,
    n_measure: int = 20,
) -> Dict[str, Any]:
    prov_device = device or torch.device("cpu")
    model.eval()
    total, trainable = _count_params(model)
    n_nodes = int(cfg["data"]["n_nodes"])
    batch = 512
    u = torch.randn(batch, device=prov_device, dtype=dtype)
    c = torch.randn(batch, n_nodes, device=prov_device, dtype=dtype)
    target = torch.randint(0, n_nodes, (batch,), device=prov_device)
    sigma = torch.full((batch,), 0.7, device=prov_device, dtype=dtype)
    with torch.no_grad():
        for _ in range(n_warmup):
            model.score(u, c, target, sigma)
        if prov_device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        for _ in range(n_measure):
            model.score(u, c, target, sigma)
        if prov_device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        peak_mem = float(torch.cuda.max_memory_allocated()) if prov_device.type == "cuda" else float("nan")
    checkpoint_bytes = int(sum(t.numel() * t.element_size() for t in model.state_dict().values()))
    flops = _flops_per_forward(model, cfg, prov_device, dtype)
    return {
        "params_total": total,
        "params_trainable": trainable,
        "flops_per_sample_estimate": flops,
        "infer_batch_size": batch,
        "infer_ms_per_batch": 1000.0 * elapsed / n_measure,
        "infer_ms_per_sample": 1000.0 * elapsed / (n_measure * batch),
        "peak_gpu_memory_mb": peak_mem / (1024 ** 2),
        "checkpoint_mb": checkpoint_bytes / (1024 ** 2),
    }
