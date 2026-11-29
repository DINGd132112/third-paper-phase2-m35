"""sadiff: Sensitivity-Aware Conditional Diffusion (M0-M3).

Independent, modular reference implementation for the Phase-II milestone framework.

Sub-packages
------------
data        : synthetic DGPs, independent trajectory splits, standardisation, oracle
models      : MDN teacher, VP noise schedule, epsilon score network
losses      : NLL / DSM / Jacobian-aware losses
targets     : oracle-Jacobian and teacher-Jacobian pseudo targets
trainers    : teacher / diffusion training loops with validation-only selection
diagnostics : gradient diagnostics and Jacobian evaluation metrics
evaluation  : multi-noise-scale evaluation and dependency statistics
experiments : M0-M3 experiment orchestration
"""

from __future__ import annotations

__version__ = "0.1.0"
