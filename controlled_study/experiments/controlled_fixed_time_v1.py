from __future__ import annotations

import argparse
import json
import os
import socket
import time
from pathlib import Path

for v in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ.setdefault(v, "1")

import numpy as np

from abc_posterior_crossover_v3 import (
    PRIORS,
    _seed_for,
    oracle_estimate,
)
from discrepancy_registry import build_registry
from models import MODELS


METHODS = (
    "L0",
    "L1-sq",
    "L1-abs",
    "L2",
    "L2-energy",
    "auto-dcov",
    "wass-sliced",
)

MODELS_TO_TEST = ("BILINEAR", "GARCH")


def decode_index(index: int, D: int):
    per_model = len(METHODS) * D

    model_index, rem = divmod(index, per_model)
    method_index, dataset_index = divmod(rem, D)

    if model_index >= len(MODELS_TO_TEST):
        raise ValueError(index)

    return (
        MODELS_TO_TEST[model_index],
        METHODS[method_index],
        dataset_index,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", type=int, required=True)
    ap.add_argument("--T", type=int, default=2000)
    ap.add_argument("--D", type=int, default=50)
    ap.add_argument("--seed", type=int, default=20260616)
    ap.add_argument("--budget-seconds", type=float, default=1200.0)
    ap.add_argument("--n-accept", type=int, default=200)
    ap.add_argument("--output-root", required=True)
    args = ap.parse_args()

    model_key, method, d = decode_index(args.index, args.D)

    model = MODELS[model_key]
    simulate = model["simulate"]
    theta0 = float(model["theta0"])
    prior = PRIORS[model_key]

    # ------------------------------------------------------------
    # Reproduce the observed dataset and proposal RNG convention
    # of the original controlled study.
    # Each discrepancy therefore sees the same proposal stream
    # prefix for a given model/dataset.
    # ------------------------------------------------------------
    rng = np.random.default_rng(
        _seed_for(args.seed, model_key, args.T, d)
    )

    x_obs = simulate(theta0, args.T, rng)

    oracle = float(oracle_estimate(model_key, x_obs))

    registry = build_registry(
        include_exact_wasserstein=False,
        include_l2_energy=True,
    )
    entry = registry[method]

    # Equal-time budget starts here.
    start = time.perf_counter()

    prep = entry["prepare"](x_obs)

    theta_values = []
    distance_values = []

    while True:
        # Check before beginning another complete proposal.
        if time.perf_counter() - start >= args.budget_seconds:
            break

        theta = float(rng.uniform(prior["lo"], prior["hi"]))
        xs = simulate(theta, args.T, rng)

        distance = float(entry["distance"](prep, xs))

        theta_values.append(theta)
        distance_values.append(distance)

    proposal_end = time.perf_counter()
    elapsed = proposal_end - start

    theta_values = np.asarray(theta_values, dtype=np.float64)
    distance_values = np.asarray(
        distance_values,
        dtype=np.float64,
    )

    N = len(theta_values)

    if N < args.n_accept:
        raise RuntimeError(
            f"Only {N} proposals generated, fewer than "
            f"n_accept={args.n_accept}"
        )

    # Fixed posterior Monte Carlo size across all discrepancies.
    idx = np.argpartition(
        distance_values,
        args.n_accept - 1,
    )[:args.n_accept]

    # Sort accepted particles by discrepancy for reproducibility.
    idx = idx[np.argsort(distance_values[idx])]

    accepted_theta = theta_values[idx]
    accepted_distance = distance_values[idx]

    posterior_mean = float(np.mean(accepted_theta))
    ci_lo, ci_hi = np.quantile(
        accepted_theta,
        [0.05, 0.95],
    )

    epsilon = float(accepted_distance[-1])
    effective_q = float(args.n_accept / N)

    out = (
        Path(args.output_root)
        / model_key
        / method
        / f"dataset_{d:03d}"
    )
    out.mkdir(parents=True, exist_ok=True)

    # Keep the complete proposal/distance history.
    np.savez_compressed(
        out / "fixed_time_result.npz",
        proposal_theta=theta_values,
        distance=distance_values,
        accepted_indices=idx,
        accepted_theta=accepted_theta,
        accepted_distance=accepted_distance,
        theta0=np.asarray(theta0),
        oracle=np.asarray(oracle),
        posterior_mean=np.asarray(posterior_mean),
        ci_lo=np.asarray(ci_lo),
        ci_hi=np.asarray(ci_hi),
        epsilon=np.asarray(epsilon),
        effective_acceptance_fraction=np.asarray(effective_q),
        n_proposals=np.asarray(N),
        n_accepted=np.asarray(args.n_accept),
        budget_seconds=np.asarray(args.budget_seconds),
        actual_proposal_seconds=np.asarray(elapsed),
    )

    metadata = {
        "experiment": "controlled-fixed-wall-clock-v1",
        "model": model_key,
        "method": method,
        "dataset": d,
        "T": args.T,
        "truth": theta0,
        "base_seed": args.seed,
        "budget_seconds": args.budget_seconds,
        "actual_proposal_seconds": elapsed,
        "n_proposals": N,
        "n_accepted": args.n_accept,
        "effective_acceptance_fraction": effective_q,
        "epsilon": epsilon,
        "posterior_mean": posterior_mean,
        "bias": posterior_mean - theta0,
        "squared_error": (posterior_mean - theta0) ** 2,
        "ci_lo": float(ci_lo),
        "ci_hi": float(ci_hi),
        "ci_width": float(ci_hi - ci_lo),
        "covers_truth": bool(ci_lo <= theta0 <= ci_hi),
        "oracle": oracle,
        "hostname": socket.gethostname(),
        "timing_scope":
            "method-specific observed preparation plus complete "
            "prior draw, simulation and discrepancy evaluations",
        "posterior_rule":
            "best 200 proposals by discrepancy; fixed posterior "
            "Monte Carlo size across methods",
    }

    with (out / "metadata.json").open("w") as f:
        json.dump(metadata, f, indent=2)

    print("==========================================")
    print("FIXED TIME ABC COMPLETE")
    print(f"model:       {model_key}")
    print(f"method:      {method}")
    print(f"dataset:     {d}")
    print(f"elapsed:     {elapsed:.3f} sec")
    print(f"proposals:   {N}")
    print(f"accepted:    {args.n_accept}")
    print(f"effective q: {effective_q:.6f}")
    print(f"epsilon:     {epsilon:.8g}")
    print(f"post mean:   {posterior_mean:.8g}")
    print(f"truth:       {theta0:.8g}")
    print("==========================================")


if __name__ == "__main__":
    main()
