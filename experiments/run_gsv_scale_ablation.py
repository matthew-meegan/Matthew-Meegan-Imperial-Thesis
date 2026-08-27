#!/usr/bin/env python
"""Ablate the common log-RMS scale channel for all seven discrepancies."""
from __future__ import annotations

import argparse
import copy

import numpy as np

from abcgsv.discrepancies import METHODS
from abcgsv.models import PARAMETER_NAMES, simulate_sv
from abcgsv.utils import load_config, project_root, stable_seed
from abcgsv.workflows import print_fit_summary, run_sv_fit


def decode_index(index: int) -> tuple[str, bool]:
    method_index, scale_index = divmod(index, 2)
    if not 0 <= method_index < len(METHODS):
        raise ValueError(index)
    return METHODS[method_index], bool(scale_index == 1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", type=int, required=True)
    parser.add_argument("--config", default=None)
    parser.add_argument("--n-jobs", type=int, default=None)
    args = parser.parse_args()
    base_cfg = load_config(args.config)
    cfg = copy.deepcopy(base_cfg)
    acfg = cfg["scale_ablation"]
    method, include_scale = decode_index(args.index)
    cfg["distance"]["include_log_scale_channel"] = include_scale
    truth = np.asarray([cfg["model"]["truth"][k] for k in PARAMETER_NAMES], dtype=float)
    obs_seed = stable_seed(acfg["base_seed"], "ablation-observed")
    x_obs = simulate_sv(
        truth, int(acfg["T"]), np.random.default_rng(obs_seed),
        burn_in=int(cfg["model"]["burn_in"]),
    )
    label = "with_scale" if include_scale else "without_scale"
    output = project_root() / "results" / "gsv_scale_ablation" / label / method
    result = run_sv_fit(
        x_obs=x_obs, method=method, config=cfg, output_dir=output,
        seed=stable_seed(acfg["base_seed"], "ablation-fit"),
        n_particles=int(acfg["particles"]),
        max_populations=int(acfg["max_populations"]),
        initial_quantile=float(cfg["simulation_study"]["initial_quantile"]),
        epsilon_quantile=float(cfg["simulation_study"]["epsilon_quantile"]),
        minimum_acceptance_rate=float(cfg["simulation_study"]["minimum_acceptance_rate"]),
        calibration_simulations=int(acfg["calibration_simulations"]),
        n_jobs=int(args.n_jobs or cfg["parallel"]["n_jobs"]),
        batch_size=int(cfg["parallel"]["batch_size"]), truth=truth,
        metadata={
            "experiment": "gsv-scale-channel-ablation",
            "include_log_scale_channel": include_scale,
            "observed_seed": int(obs_seed),
        },
    )
    print_fit_summary(result, truth)


if __name__ == "__main__":
    main()
