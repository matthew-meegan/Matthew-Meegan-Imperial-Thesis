#!/usr/bin/env python
from __future__ import annotations

import argparse
import copy

import numpy as np

from abcgsv.utils import load_config, project_root, stable_seed
from abcgsv.workflows import print_fit_summary, run_sv_fit


EMBEDDING_DIMS = (2, 5)


def decode_index(index: int, seeds: list[int]) -> tuple[int, int, int]:
    n_seeds = len(seeds)
    k_index, seed_index = divmod(index, n_seeds)
    if not 0 <= k_index < len(EMBEDDING_DIMS):
        raise ValueError(index)
    return EMBEDDING_DIMS[k_index], seed_index, int(seeds[seed_index])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", type=int, required=True)
    parser.add_argument("--config", default=None)
    parser.add_argument("--n-jobs", type=int, default=None)
    args = parser.parse_args()

    cfg = copy.deepcopy(load_config(args.config))
    rcfg = cfg["real_data"]

    k, seed_index, seed = decode_index(args.index, rcfg["seeds"])
    cfg["distance"]["wasserstein_embedding_dim"] = int(k)

    data_path = project_root() / "data" / "sp500_returns.npz"
    with np.load(data_path, allow_pickle=False) as f:
        train = f["train"]
        first_date = str(f["train_dates"][0])
        last_date = str(f["train_dates"][-1])

    output = (
        project_root()
        / "results"
        / "wasserstein_embedding_sensitivity"
        / f"k_{k}"
        / f"seed_{seed_index}"
    )

    result = run_sv_fit(
        x_obs=train,
        method="wass-sliced",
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
            "experiment": "sp500-wasserstein-embedding-sensitivity",
            "embedding_dim": int(k),
            "seed_index": int(seed_index),
            "data_file": str(data_path),
            "train_first_date": first_date,
            "train_last_date": last_date,
        },
    )

    print(
        f"Completed Wasserstein sensitivity "
        f"k={k}, seed_index={seed_index}"
    )
    print_fit_summary(result)


if __name__ == "__main__":
    main()
