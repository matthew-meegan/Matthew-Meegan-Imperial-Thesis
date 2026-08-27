#!/usr/bin/env python
from __future__ import annotations

import argparse

import numpy as np

from abcgsv.discrepancies import METHODS
from abcgsv.models import PARAMETER_NAMES, simulate_sv
from abcgsv.utils import load_config, project_root, stable_seed
from abcgsv.workflows import print_fit_summary, run_sv_fit


DEEP_MAX_POPULATIONS = 20


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", type=int, required=True)
    parser.add_argument("--config", default=None)
    parser.add_argument("--n-jobs", type=int, default=16)
    args = parser.parse_args()

    if not 0 <= args.index < 2 * len(METHODS):
        raise ValueError(
            f"index must be between 0 and {2 * len(METHODS) - 1}"
        )

    cfg = load_config(args.config)

    if args.index < len(METHODS):
        # Same simulated dataset and fitting seed as dataset_000.
        method = METHODS[args.index]
        scfg = cfg["simulation_study"]

        truth = np.asarray(
            [cfg["model"]["truth"][name] for name in PARAMETER_NAMES],
            dtype=float,
        )

        observed_seed = stable_seed(
            scfg["base_seed"], "gsv-observed", 0
        )
        fit_seed = stable_seed(
            scfg["base_seed"], "gsv-fit", 0
        )

        observed = simulate_sv(
            truth,
            T=int(scfg["T"]),
            rng=np.random.default_rng(observed_seed),
            burn_in=int(cfg["model"]["burn_in"]),
        )

        output_dir = (
            project_root()
            / "results"
            / "gsv_deep"
            / "simulation"
            / method
        )

        result = run_sv_fit(
            x_obs=observed,
            method=method,
            config=cfg,
            output_dir=output_dir,
            seed=fit_seed,
            n_particles=int(scfg["particles"]),
            max_populations=DEEP_MAX_POPULATIONS,
            initial_quantile=float(scfg["initial_quantile"]),
            epsilon_quantile=float(scfg["epsilon_quantile"]),
            minimum_acceptance_rate=float(
                scfg["minimum_acceptance_rate"]
            ),
            calibration_simulations=int(
                cfg["distance"]["calibration_simulations"]
            ),
            n_jobs=args.n_jobs,
            batch_size=int(cfg["parallel"]["batch_size"]),
            truth=truth,
            metadata={
                "experiment": "gsv-deep-simulation-check",
                "dataset_index": 0,
                "observed_seed": int(observed_seed),
                "maximum_populations": DEEP_MAX_POPULATIONS,
            },
        )

        print(f"Completed deep simulated check: {method}")
        print_fit_summary(result, truth)
        return

    # Same real-data seed as seed_0.
    method = METHODS[args.index - len(METHODS)]
    rcfg = cfg["real_data"]

    data_path = project_root() / "data" / "sp500_returns.npz"

    with np.load(data_path, allow_pickle=False) as f:
        train = np.asarray(f["train"], dtype=float)
        first_date = str(f["train_dates"][0])
        last_date = str(f["train_dates"][-1])

    real_seed = int(rcfg["seeds"][0])

    output_dir = (
        project_root()
        / "results"
        / "gsv_deep"
        / "real"
        / method
    )

    result = run_sv_fit(
        x_obs=train,
        method=method,
        config=cfg,
        output_dir=output_dir,
        seed=stable_seed(real_seed, "real-fit"),
        n_particles=int(rcfg["particles"]),
        max_populations=DEEP_MAX_POPULATIONS,
        initial_quantile=float(rcfg["initial_quantile"]),
        epsilon_quantile=float(rcfg["epsilon_quantile"]),
        minimum_acceptance_rate=float(
            rcfg["minimum_acceptance_rate"]
        ),
        calibration_simulations=int(
            cfg["distance"]["calibration_simulations"]
        ),
        n_jobs=args.n_jobs,
        batch_size=int(cfg["parallel"]["batch_size"]),
        truth=None,
        metadata={
            "experiment": "gsv-deep-real-check",
            "seed_index": 0,
            "data_file": str(data_path),
            "train_first_date": first_date,
            "train_last_date": last_date,
            "maximum_populations": DEEP_MAX_POPULATIONS,
        },
    )

    print(f"Completed deep real-data check: {method}")
    print_fit_summary(result)


if __name__ == "__main__":
    main()
