#!/usr/bin/env python
"""Repeated SMC seeds on one fixed simulated GSV dataset."""
from __future__ import annotations

import argparse

import numpy as np

from abcgsv.discrepancies import METHODS
from abcgsv.models import PARAMETER_NAMES, simulate_sv
from abcgsv.utils import load_config, project_root, stable_seed
from abcgsv.workflows import print_fit_summary, run_sv_fit


def decode_index(index: int, seeds: list[int]) -> tuple[str, int, int]:
    method_index, seed_index = divmod(index, len(seeds))
    if not 0 <= method_index < len(METHODS):
        raise ValueError(index)
    return METHODS[method_index], seed_index, int(seeds[seed_index])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", type=int, required=True)
    parser.add_argument("--config", default=None)
    parser.add_argument("--n-jobs", type=int, default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    scfg = cfg["stability"]
    method, seed_index, run_seed = decode_index(args.index, scfg["seeds"])
    truth = np.asarray([cfg["model"]["truth"][k] for k in PARAMETER_NAMES], dtype=float)
    obs_seed = stable_seed(scfg["base_seed"], "stability-observed")
    x_obs = simulate_sv(
        truth, int(scfg["T"]), np.random.default_rng(obs_seed),
        burn_in=int(cfg["model"]["burn_in"]),
    )
    output = project_root() / "results" / "gsv_stability" / method / f"seed_{seed_index}"
    result = run_sv_fit(
        x_obs=x_obs, method=method, config=cfg, output_dir=output,
        seed=stable_seed(run_seed, "stability-fit"),
        n_particles=int(scfg["particles"]),
        max_populations=int(scfg["max_populations"]),
        initial_quantile=float(cfg["simulation_study"]["initial_quantile"]),
        epsilon_quantile=float(cfg["simulation_study"]["epsilon_quantile"]),
        minimum_acceptance_rate=float(cfg["simulation_study"]["minimum_acceptance_rate"]),
        calibration_simulations=int(scfg["calibration_simulations"]),
        n_jobs=int(args.n_jobs or cfg["parallel"]["n_jobs"]),
        batch_size=int(cfg["parallel"]["batch_size"]), truth=truth,
        metadata={
            "experiment": "gsv-smc-seed-stability",
            "seed_index": seed_index,
            "observed_seed": int(obs_seed),
        },
    )
    print_fit_summary(result, truth)


if __name__ == "__main__":
    main()
