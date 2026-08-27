#!/usr/bin/env python
from __future__ import annotations

import argparse
import copy

import numpy as np

from abcgsv.models import simulate_sv
from abcgsv.utils import load_config, project_root, stable_seed
from abcgsv.workflows import print_fit_summary, run_sv_fit


METHODS = ("L2", "L2-energy")
LAG_CUTOFFS = (2, 10, 20)
SETTINGS = ("simulation", "real")


def decode_index(index: int):
    combinations = [
        (setting, method, L)
        for setting in SETTINGS
        for method in METHODS
        for L in LAG_CUTOFFS
    ]
    if not 0 <= index < len(combinations):
        raise ValueError(index)
    return combinations[index]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", type=int, required=True)
    parser.add_argument("--config", default=None)
    parser.add_argument("--n-jobs", type=int, default=None)
    args = parser.parse_args()

    cfg = copy.deepcopy(load_config(args.config))
    setting, method, L = decode_index(args.index)

    # L means use every lag 1,...,L.
    cfg["distance"]["lags"] = list(range(1, L + 1))

    if setting == "simulation":
        scfg = cfg["simulation_study"]

        truth = np.asarray(
            [cfg["model"]["truth"][k] for k in ("pi", "phi", "sigma_eta")],
            dtype=float,
        )

        # Match dataset_000 from the main repeated GSV study exactly.
        dataset_index = 0
        observed_seed = stable_seed(
            scfg["base_seed"], "gsv-observed", dataset_index
        )
        fit_seed = stable_seed(
            scfg["base_seed"], "gsv-fit", dataset_index
        )

        x_obs = simulate_sv(
            truth,
            int(scfg["T"]),
            np.random.default_rng(observed_seed),
            burn_in=int(cfg["model"]["burn_in"]),
        )

        output = (
            project_root()
            / "results"
            / "lag_sensitivity"
            / "simulation"
            / method
            / f"L_{L}"
        )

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
            minimum_acceptance_rate=float(
                scfg["minimum_acceptance_rate"]
            ),
            calibration_simulations=int(
                cfg["distance"]["calibration_simulations"]
            ),
            n_jobs=int(args.n_jobs or cfg["parallel"]["n_jobs"]),
            batch_size=int(cfg["parallel"]["batch_size"]),
            truth=truth,
            metadata={
                "experiment": "lag-cutoff-sensitivity",
                "setting": "simulation",
                "dataset_index": 0,
                "lag_cutoff": int(L),
                "lags": list(range(1, L + 1)),
                "observed_seed": int(observed_seed),
                "baseline_L": 5,
            },
        )

        print(
            f"Completed simulation lag sensitivity "
            f"method={method}, L={L}"
        )
        print_fit_summary(result, truth)

    else:
        rcfg = cfg["real_data"]

        data_path = project_root() / "data" / "sp500_returns.npz"
        with np.load(data_path, allow_pickle=False) as f:
            train = f["train"]
            first_date = str(f["train_dates"][0])
            last_date = str(f["train_dates"][-1])

        # Match seed_0 of the main S&P fit exactly.
        seed_index = 0
        seed = int(rcfg["seeds"][seed_index])
        fit_seed = stable_seed(seed, "real-fit")

        output = (
            project_root()
            / "results"
            / "lag_sensitivity"
            / "real"
            / method
            / f"L_{L}"
        )

        result = run_sv_fit(
            x_obs=train,
            method=method,
            config=cfg,
            output_dir=output,
            seed=fit_seed,
            n_particles=int(rcfg["particles"]),
            max_populations=int(rcfg["max_populations"]),
            initial_quantile=float(rcfg["initial_quantile"]),
            epsilon_quantile=float(rcfg["epsilon_quantile"]),
            minimum_acceptance_rate=float(
                rcfg["minimum_acceptance_rate"]
            ),
            calibration_simulations=int(
                cfg["distance"]["calibration_simulations"]
            ),
            n_jobs=int(args.n_jobs or cfg["parallel"]["n_jobs"]),
            batch_size=int(cfg["parallel"]["batch_size"]),
            truth=None,
            metadata={
                "experiment": "lag-cutoff-sensitivity",
                "setting": "real",
                "seed_index": 0,
                "lag_cutoff": int(L),
                "lags": list(range(1, L + 1)),
                "baseline_L": 5,
                "data_file": str(data_path),
                "train_first_date": first_date,
                "train_last_date": last_date,
            },
        )

        print(
            f"Completed real-data lag sensitivity "
            f"method={method}, L={L}"
        )
        print_fit_summary(result)


if __name__ == "__main__":
    main()
