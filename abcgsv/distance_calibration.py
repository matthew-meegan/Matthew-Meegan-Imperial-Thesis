from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from joblib import Parallel, delayed

from .discrepancies import distance_components, prepare_observed
from .priors import JointPrior
from .utils import stable_seed


@dataclass(frozen=True)
class DistanceCalibration:
    dep_scale: float
    marginal_scale: float
    dep_values: np.ndarray
    marginal_values: np.ndarray


def _calibration_one(i: int, theta: np.ndarray, seed: int,
                     simulate: Callable[[np.ndarray, np.random.Generator], np.ndarray],
                     prep: dict) -> tuple[float, float]:
    rng = np.random.default_rng(stable_seed(seed, "calibration", i))
    x = simulate(theta, rng)
    return distance_components(prep, x)


def calibrate_distance(
    x_obs: np.ndarray,
    method: str,
    config: dict,
    prior: JointPrior,
    simulate: Callable[[np.ndarray, np.random.Generator], np.ndarray],
    n_simulations: int,
    seed: int,
    n_jobs: int = 1,
) -> tuple[dict, DistanceCalibration]:
    """Prior-predictive robust scaling for the dependence and log-scale channels.

    The theta draws and simulation seeds depend on the dataset seed, not on the
    discrepancy name. Consequently separate method jobs use the same calibration
    parameter/data draws, preserving a fair comparison.
    """
    prep = prepare_observed(method, x_obs, config, projection_seed=stable_seed(seed, "projections"))
    prior_rng = np.random.default_rng(stable_seed(seed, "calibration-prior"))
    theta = prior.sample(prior_rng, size=int(n_simulations))
    if n_jobs == 1:
        values = [_calibration_one(i, theta[i], seed, simulate, prep) for i in range(len(theta))]
    else:
        values = Parallel(n_jobs=n_jobs, backend="loky", batch_size="auto")(
            delayed(_calibration_one)(i, theta[i], seed, simulate, prep)
            for i in range(len(theta))
        )
    dep = np.asarray([v[0] for v in values], dtype=float)
    marginal = np.asarray([v[1] for v in values], dtype=float)
    finite_dep = dep[np.isfinite(dep) & (dep > 0)]
    finite_marg = marginal[np.isfinite(marginal) & (marginal > 0)]
    if len(finite_dep) < max(10, n_simulations // 10):
        raise RuntimeError(f"Too few finite positive dependence calibration values for {method}")
    if len(finite_marg) < max(10, n_simulations // 10):
        raise RuntimeError("Too few finite positive scale calibration values")
    # Median prior-predictive distance is robust to extreme simulated volatility.
    calibration = DistanceCalibration(
        dep_scale=float(np.median(finite_dep)),
        marginal_scale=float(np.median(finite_marg)),
        dep_values=dep,
        marginal_values=marginal,
    )
    return prep, calibration
