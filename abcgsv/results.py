from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .models import PARAMETER_NAMES
from .smc_abc import SMCResult
from .utils import atomic_write_json, weighted_quantile


def posterior_summary(result: SMCResult, ci_level: float = 0.9,
                      truth: np.ndarray | None = None) -> dict[str, Any]:
    alpha = (1.0 - ci_level) / 2.0
    rows: dict[str, Any] = {}
    for j, name in enumerate(PARAMETER_NAMES):
        x = result.particles[:, j]
        mean = float(np.sum(result.weights * x))
        q_lo, q_med, q_hi = weighted_quantile(x, [alpha, 0.5, 1.0 - alpha], result.weights)
        row: dict[str, Any] = {
            "mean": mean,
            "median": float(q_med),
            "ci_low": float(q_lo),
            "ci_high": float(q_hi),
            "ci_width": float(q_hi - q_lo),
        }
        if truth is not None:
            value = float(truth[j])
            row.update({
                "truth": value,
                "bias": mean - value,
                "squared_error": (mean - value) ** 2,
                "absolute_error": abs(mean - value),
                "covers_truth": bool(q_lo <= value <= q_hi),
            })
        rows[name] = row
    rows["smc"] = {
        "populations": int(len(result.epsilons)),
        "final_epsilon": float(result.epsilons[-1]),
        "final_acceptance_rate": float(result.acceptance_rates[-1]),
        "final_ess": float(result.ess[-1]),
        "total_simulations": int(result.simulations_per_population.sum()),
        "elapsed_seconds": float(result.elapsed_seconds),
        "dep_scale": float(result.dep_scale),
        "marginal_scale": float(result.marginal_scale),
    }
    return rows


def save_run_metadata(path: str | Path, metadata: dict[str, Any],
                      result: SMCResult, ci_level: float,
                      truth: np.ndarray | None = None) -> None:
    payload = dict(metadata)
    payload["posterior_summary"] = posterior_summary(result, ci_level=ci_level, truth=truth)
    atomic_write_json(path, payload)
