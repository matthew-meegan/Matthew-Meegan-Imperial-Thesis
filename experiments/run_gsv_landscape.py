#!/usr/bin/env python
"""One-at-a-time GSV identification landscapes for every discrepancy.

For one fixed observed GSV series, vary one parameter over a pre-specified grid
while holding the other two at truth. At each grid point average calibrated
observed-to-simulated distances over common-random-number replications.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

from abcgsv.distance_calibration import calibrate_distance
from abcgsv.discrepancies import METHODS, calibrated_distance
from abcgsv.models import PARAMETER_NAMES, simulate_sv
from abcgsv.priors import prior_from_config
from abcgsv.utils import atomic_save_npz, atomic_write_json, load_config, project_root, stable_seed


def decode_index(index: int) -> tuple[str, str]:
    method_index, parameter_index = divmod(index, len(PARAMETER_NAMES))
    if not 0 <= method_index < len(METHODS):
        raise ValueError(index)
    return METHODS[method_index], PARAMETER_NAMES[parameter_index]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", type=int, required=True)
    parser.add_argument("--config", default=None)
    parser.add_argument("--n-jobs", type=int, default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    lcfg = cfg["landscape"]
    method, parameter = decode_index(args.index)
    n_jobs = int(args.n_jobs or cfg["parallel"]["n_jobs"])
    truth = np.asarray([cfg["model"]["truth"][k] for k in PARAMETER_NAMES], dtype=float)
    p_index = PARAMETER_NAMES.index(parameter)
    T = int(lcfg["T"])
    obs_seed = stable_seed(lcfg["base_seed"], "landscape-observed")
    x_obs = simulate_sv(truth, T, np.random.default_rng(obs_seed), burn_in=int(cfg["model"]["burn_in"]))

    prior = prior_from_config(cfg)
    fit_seed = stable_seed(lcfg["base_seed"], "landscape-calibration")

    def sim(theta: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        return simulate_sv(theta, T, rng, burn_in=int(cfg["model"]["burn_in"]))

    prep, calibration = calibrate_distance(
        x_obs=x_obs, method=method, config=cfg, prior=prior, simulate=sim,
        n_simulations=int(lcfg["calibration_simulations"]), seed=fit_seed,
        n_jobs=n_jobs,
    )
    grid_low, grid_high = map(float, lcfg["grids"][parameter])
    grid = np.linspace(grid_low, grid_high, int(lcfg["grid_points"]))
    # Ensure the true value is represented exactly.
    grid = np.unique(np.concatenate([grid, [truth[p_index]]]))
    M = int(lcfg["replicates_per_grid"])
    include_scale = bool(cfg["distance"]["include_log_scale_channel"])

    def one(g: int, m: int) -> float:
        theta = truth.copy()
        theta[p_index] = grid[g]
        # Method-independent seed: identical simulated series are scored by every
        # discrepancy for a given parameter/grid/replicate combination.
        rng = np.random.default_rng(stable_seed(lcfg["base_seed"], "landscape-sim", parameter, g, m))
        x = sim(theta, rng)
        return calibrated_distance(
            prep, x, calibration.dep_scale, calibration.marginal_scale,
            include_log_scale=include_scale,
        )

    jobs = [(g, m) for g in range(len(grid)) for m in range(M)]
    values = Parallel(n_jobs=n_jobs, backend="loky", batch_size="auto")(
        delayed(one)(g, m) for g, m in jobs
    )
    matrix = np.asarray(values, dtype=float).reshape(len(grid), M)
    mean = np.mean(matrix, axis=1)
    sd = np.std(matrix, axis=1, ddof=1)
    se = sd / np.sqrt(M)
    argmin = int(np.argmin(mean))

    out = project_root() / "results" / "gsv_landscape" / method / parameter
    out.mkdir(parents=True, exist_ok=True)
    atomic_save_npz(
        out / "landscape.npz", grid=grid, distances=matrix,
        mean_distance=mean, sd_distance=sd, se_distance=se, truth=truth,
    )
    atomic_write_json(out / "summary.json", {
        "experiment": "gsv-one-at-a-time-landscape",
        "method": method,
        "parameter": parameter,
        "T": T,
        "replicates_per_grid": M,
        "truth": float(truth[p_index]),
        "argmin": float(grid[argmin]),
        "argmin_error": float(grid[argmin] - truth[p_index]),
        "dep_scale": calibration.dep_scale,
        "marginal_scale": calibration.marginal_scale,
        "observed_seed": int(obs_seed),
    })
    print(json.dumps({"method": method, "parameter": parameter, "argmin": float(grid[argmin])}, indent=2))


if __name__ == "__main__":
    main()
