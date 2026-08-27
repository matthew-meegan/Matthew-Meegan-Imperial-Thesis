from __future__ import annotations

import argparse
import csv
import json
import os
import time
import zlib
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

from models import MODELS
from abc_posterior_crossover_v3 import PRIORS
from discrepancy_registry import build_registry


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


def seed_for(*parts):
    ints = []
    for p in parts:
        if isinstance(p, str):
            ints.append(zlib.crc32(p.encode()) & 0xffffffff)
        else:
            ints.append(int(p))
    return np.random.SeedSequence(ints)


def decode(index):
    model_i, method_i = divmod(index, len(METHODS))
    return MODELS_TO_TEST[model_i], METHODS[method_i]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", type=int, required=True)
    ap.add_argument("--T", type=int, default=2000)
    ap.add_argument("--repetitions", type=int, default=20)
    ap.add_argument("--output-root", required=True)
    args = ap.parse_args()

    model_key, method = decode(args.index)

    sim = MODELS[model_key]["simulate"]
    truth = float(MODELS[model_key]["theta0"])
    prior = PRIORS[model_key]

    # Same observed path for every discrepancy within a model.
    obs_rng = np.random.default_rng(
        seed_for(20260811, model_key, args.T, "observed")
    )
    x_obs = sim(truth, args.T, obs_rng)

    registry = build_registry(
        include_exact_wasserstein=False,
        include_l2_energy=True,
    )
    entry = registry[method]

    t0 = time.perf_counter()
    prep = entry["prepare"](x_obs)
    prep_seconds = time.perf_counter() - t0

    rows = []

    # Fixed proposal/simulation seeds, therefore every method sees
    # equivalent proposal draws and simulated workloads.
    for r in range(args.repetitions):
        rng = np.random.default_rng(
            seed_for(20260811, model_key, args.T, "proposal", r)
        )

        theta = float(rng.uniform(prior["lo"], prior["hi"]))

        start_total = time.perf_counter()
        xs = sim(theta, args.T, rng)
        after_sim = time.perf_counter()

        distance = float(entry["distance"](prep, xs))
        end = time.perf_counter()

        rows.append({
            "model": model_key,
            "method": method,
            "T": args.T,
            "rep": r,
            "theta": theta,
            "distance": distance,
            "simulation_seconds": after_sim - start_total,
            "distance_seconds": end - after_sim,
            "total_seconds": end - start_total,
        })

    out = Path(args.output_root)
    out.mkdir(parents=True, exist_ok=True)

    csv_path = out / f"{model_key}__{method}.csv"

    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    total = np.array([r["total_seconds"] for r in rows])
    distance_times = np.array([r["distance_seconds"] for r in rows])
    simulation_times = np.array([r["simulation_seconds"] for r in rows])

    summary = {
        "model": model_key,
        "method": method,
        "T": args.T,
        "repetitions": args.repetitions,
        "prepare_seconds": prep_seconds,
        "mean_simulation_seconds": float(simulation_times.mean()),
        "mean_distance_seconds": float(distance_times.mean()),
        "median_distance_seconds": float(np.median(distance_times)),
        "mean_total_seconds_per_proposal": float(total.mean()),
        "median_total_seconds_per_proposal": float(np.median(total)),
        "proposals_per_minute_mean": float(60.0 / total.mean()),
    }

    with (
        out / f"{model_key}__{method}.json"
    ).open("w") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))
    print("THROUGHPUT_CALIBRATION_COMPLETE")


if __name__ == "__main__":
    main()
