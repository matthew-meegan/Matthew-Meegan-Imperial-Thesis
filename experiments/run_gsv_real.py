#!/usr/bin/env python
from __future__ import annotations

import argparse

import numpy as np

from abcgsv.discrepancies import METHODS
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
    rcfg = cfg["real_data"]
    method, seed_index, seed = decode_index(args.index, rcfg["seeds"])
    data_path = project_root() / "data" / "sp500_returns.npz"
    if not data_path.exists():
        raise FileNotFoundError(f"Run scripts/fetch_sp500.py first: {data_path}")
    with np.load(data_path, allow_pickle=False) as f:
        train = f["train"]
        first_date = str(f["train_dates"][0])
        last_date = str(f["train_dates"][-1])
    output = project_root() / "results" / "gsv_real" / method / f"seed_{seed_index}"
    result = run_sv_fit(
        x_obs=train,
        method=method,
        config=cfg,
        output_dir=output,
        seed=stable_seed(seed, "real-fit"),
        n_particles=int(rcfg["particles"]),
        max_populations=int(rcfg["max_populations"]),
        initial_quantile=float(rcfg["initial_quantile"]),
        epsilon_quantile=float(rcfg["epsilon_quantile"]),
        minimum_acceptance_rate=float(rcfg["minimum_acceptance_rate"]),
        calibration_simulations=int(cfg["distance"]["calibration_simulations"]),
        n_jobs=int(args.n_jobs or cfg["parallel"]["n_jobs"]),
        batch_size=int(cfg["parallel"]["batch_size"]),
        truth=None,
        metadata={
            "experiment": "gsv-real-sp500",
            "seed_index": seed_index,
            "data_file": str(data_path),
            "train_first_date": first_date,
            "train_last_date": last_date,
        },
    )
    print(f"Completed real-data method={method}, seed_index={seed_index}")
    print_fit_summary(result)


if __name__ == "__main__":
    main()
