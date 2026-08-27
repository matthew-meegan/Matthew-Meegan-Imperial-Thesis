#!/usr/bin/env python
from __future__ import annotations

import argparse

import numpy as np

from abcgsv.discrepancies import METHODS
from abcgsv.predictive import posterior_predictive_features, ppc_summary
from abcgsv.smc_abc import load_smc_result
from abcgsv.sv_particle_filter import predictive_logscore_mixture
from abcgsv.utils import atomic_save_npz, atomic_write_json, load_config, project_root, stable_seed


def canonical_posterior(method: str, seed_index: int) -> tuple[np.ndarray, np.ndarray]:
    """Use one pre-specified SMC run for formal predictive comparison.

    The other real-data seeds diagnose algorithmic stability. They are not mixed
    into the formal posterior because adaptive runs may terminate at slightly
    different final tolerances.
    """
    path = project_root() / "results" / "gsv_real" / method / f"seed_{seed_index}" / "smc_result.npz"
    result = load_smc_result(path)
    if not result.complete:
        raise RuntimeError(f"Incomplete real-data fit: {path}")
    w = result.weights / result.weights.sum()
    return result.particles, w


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", type=int, required=True)
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    method = METHODS[args.index]
    rcfg = cfg["real_data"]
    pcfg = cfg["predictive"]
    with np.load(project_root() / "data" / "sp500_returns.npz", allow_pickle=False) as f:
        train = f["train"]
        test = f["test"]
        test_dates = f["test_dates"]
    canonical_seed = int(pcfg["real_seed_index"])
    particles, weights = canonical_posterior(method, canonical_seed)
    rng = np.random.default_rng(stable_seed(pcfg["base_seed"], method, "theta-subsample"))
    n_theta = min(int(pcfg["posterior_draws"]), len(particles))
    idx = rng.choice(len(particles), size=n_theta, replace=True, p=weights)
    theta_eval = particles[idx]
    theta_weights = np.full(n_theta, 1.0 / n_theta)

    features, _ = posterior_predictive_features(
        posterior_theta=particles,
        posterior_weights=weights,
        T=len(train),
        n_draws=int(pcfg["ppc_draws"]),
        seed=stable_seed(pcfg["base_seed"], method, "ppc"),
        burn_in=int(cfg["model"]["burn_in"]),
    )
    ppc = ppc_summary(train, features)
    predictive = predictive_logscore_mixture(
        train=train,
        test=test,
        posterior_theta=theta_eval,
        posterior_weights=theta_weights,
        n_filter_particles=int(pcfg["filter_particles"]),
        seed=stable_seed(pcfg["base_seed"], method, "heldout"),
    )
    out_dir = project_root() / "results" / "gsv_predictive" / method
    out_dir.mkdir(parents=True, exist_ok=True)
    atomic_save_npz(
        out_dir / "predictive_arrays.npz",
        test_dates=test_dates,
        observed_test=test,
        incremental_log_scores=predictive["incremental_log_scores"],
        predicted_variance=predictive["predicted_variance"],
        theta_eval=theta_eval,
        **{f"ppc_{k}": v for k, v in features.items()},
    )
    atomic_write_json(out_dir / "predictive_summary.json", {
        "method": method,
        "n_train": int(len(train)),
        "n_test": int(len(test)),
        "posterior_theta_draws_for_score": n_theta,
        "canonical_real_seed_index": canonical_seed,
        "filter_particles": int(pcfg["filter_particles"]),
        "total_log_score": predictive["total_log_score"],
        "mean_log_score": predictive["mean_log_score"],
        "variance_forecast_rmse_against_squared_return": float(
            np.sqrt(np.mean((predictive["predicted_variance"] - test ** 2) ** 2))
        ),
        "ppc": ppc,
    })
    print(f"Completed predictive evaluation: {method}")
    print(f"Total held-out log score: {predictive['total_log_score']:.3f}")


if __name__ == "__main__":
    main()
