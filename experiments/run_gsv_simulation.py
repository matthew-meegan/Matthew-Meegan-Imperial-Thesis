#!/usr/bin/env python
from __future__ import annotations

import argparse

import numpy as np

from abcgsv.discrepancies import METHODS
from abcgsv.models import simulate_sv
from abcgsv.utils import load_config, project_root, stable_seed
from abcgsv.workflows import print_fit_summary, run_sv_fit


def decode_index(index: int, datasets: int) -> tuple[str, int]:
    method_index, dataset_index = divmod(index, datasets)
    if not 0 <= method_index < len(METHODS):
        raise ValueError(f"Array index {index} outside 0..{len(METHODS)*datasets-1}")
    return METHODS[method_index], dataset_index


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", type=int, required=True)
    parser.add_argument("--config", default=None)
    parser.add_argument("--n-jobs", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    scfg = cfg["simulation_study"]
    D = int(scfg["datasets"])
    method, d = decode_index(args.index, D)
    truth = np.asarray([cfg["model"]["truth"][k] for k in ("pi", "phi", "sigma_eta")])
    observed_seed = stable_seed(scfg["base_seed"], "gsv-observed", d)
    fit_seed = stable_seed(scfg["base_seed"], "gsv-fit", d)
    x_obs = simulate_sv(
        truth, int(scfg["T"]), np.random.default_rng(observed_seed),
        burn_in=int(cfg["model"]["burn_in"]),
    )
    output = project_root() / "results" / "gsv_sim" / method / f"dataset_{d:03d}"
    result = run_sv_fit(
        x_obs=x_obs,
        method=method,
        config=cfg,
        output_dir=output,
        seed=fit_seed,
        n_particles=int(scfg["particles"]),
        max_populations=int(scfg["max_populations"]),
        initial_quantile=float(scfg["initial_quantile"]),
        epsilon_quantile=float(scfg["epsilon_quantile"]),
        minimum_acceptance_rate=float(scfg["minimum_acceptance_rate"]),
        calibration_simulations=int(cfg["distance"]["calibration_simulations"]),
        n_jobs=int(args.n_jobs or cfg["parallel"]["n_jobs"]),
        batch_size=int(cfg["parallel"]["batch_size"]),
        truth=truth,
        metadata={
            "experiment": "gsv-simulation-D50",
            "dataset_index": d,
            "observed_seed": int(observed_seed),
        },
    )
    print(f"Completed method={method}, dataset={d}")
    print_fit_summary(result, truth)


if __name__ == "__main__":
    main()
