#!/usr/bin/env python
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from abcgsv.discrepancies import METHODS
from abcgsv.models import simulate_sv
from abcgsv.utils import load_config, project_root, stable_seed
from abcgsv.workflows import print_fit_summary, run_sv_fit


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=None)
    parser.add_argument("--methods", nargs="+", default=list(METHODS))
    parser.add_argument("--n-jobs", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    pilot = cfg["pilot"]
    truth = np.asarray([cfg["model"]["truth"][k] for k in ("pi", "phi", "sigma_eta")])
    obs_seed = stable_seed(pilot["base_seed"], "pilot-observed")
    x_obs = simulate_sv(
        truth, int(pilot["T"]), np.random.default_rng(obs_seed),
        burn_in=int(cfg["model"]["burn_in"]),
    )
    n_jobs = int(args.n_jobs or cfg["parallel"]["n_jobs"])
    failures: list[str] = []
    for method in args.methods:
        print("=" * 78)
        print(f"PILOT: {method}")
        out = project_root() / "results" / "gsv_pilot" / method
        result = run_sv_fit(
            x_obs=x_obs,
            method=method,
            config=cfg,
            output_dir=out,
            seed=stable_seed(pilot["base_seed"], "pilot-fit"),
            n_particles=int(pilot["particles"]),
            max_populations=int(pilot["max_populations"]),
            initial_quantile=0.5,
            epsilon_quantile=0.5,
            minimum_acceptance_rate=0.001,
            calibration_simulations=int(pilot["calibration_simulations"]),
            n_jobs=n_jobs,
            batch_size=int(cfg["parallel"]["batch_size"]),
            truth=truth,
            metadata={"experiment": "gsv-pilot", "observed_seed": int(obs_seed)},
        )
        print_fit_summary(result, truth)
        if not np.isfinite(result.particles).all():
            failures.append(f"{method}: non-finite particles")
        if result.ess[-1] < 0.03 * len(result.weights):
            failures.append(f"{method}: final ESS below 3%")
        if result.acceptance_rates[-1] < 0.0005:
            failures.append(f"{method}: final acceptance below 0.05%")
    if failures:
        raise SystemExit("Pilot gate failed:\n" + "\n".join(failures))
    print("PILOT_GATE_PASSED")


if __name__ == "__main__":
    main()
