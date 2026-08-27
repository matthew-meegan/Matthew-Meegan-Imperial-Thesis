from __future__ import annotations

import argparse
import csv
import json
import os
from itertools import combinations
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

try:
    from joblib import Parallel, delayed
except ImportError:
    Parallel = delayed = None


METHODS = (
    "L0",
    "L1-sq",
    "L1-abs",
    "L2",
    "L2-energy",
    "auto-dcov",
    "wass-sliced",
)

Q_VALUES = (0.01, 0.02, 0.05, 0.10)


def draw_prior(model, rng):
    p = PRIORS[model]
    return rng.uniform(p["lo"], p["hi"])


def one_dataset(d, model, T, n_abc, seed):
    m = MODELS[model]
    sim = m["simulate"]
    theta0 = float(m["theta0"])

    # Exact deterministic seed convention used in the original study.
    rng = np.random.default_rng(_seed_for(seed, model, T, d))

    # Exact original order: observed path first.
    x_obs = sim(theta0, T, rng)
    oracle = float(oracle_estimate(model, x_obs))

    registry = build_registry(
        include_exact_wasserstein=False,
        include_l2_energy=True,
    )

    preps = {
        key: registry[key]["prepare"](x_obs)
        for key in METHODS
    }

    theta = np.empty(n_abc, dtype=np.float64)
    distances = {
        key: np.empty(n_abc, dtype=np.float64)
        for key in METHODS
    }

    for i in range(n_abc):
        th = draw_prior(model, rng)
        xs = sim(th, T, rng)

        theta[i] = th

        for key in METHODS:
            distances[key][i] = registry[key]["distance"](
                preps[key], xs
            )

    return d, theta0, oracle, theta, distances


def accepted_indices(distance, q):
    n_keep = max(1, int(len(distance) * q))
    return np.argpartition(distance, n_keep - 1)[:n_keep]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--model",
        required=True,
        choices=["BILINEAR", "GARCH"],
    )
    ap.add_argument("--T", type=int, default=2000)
    ap.add_argument("--d-obs", type=int, default=50)
    ap.add_argument("--n-abc", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=20260616)
    ap.add_argument("--n-jobs", type=int, default=25)
    ap.add_argument("--output-root", required=True)
    args = ap.parse_args()

    out = Path(args.output_root) / args.model
    out.mkdir(parents=True, exist_ok=True)

    if Parallel is not None and args.n_jobs != 1:
        results = Parallel(
            n_jobs=args.n_jobs,
            backend="loky",
            verbose=5,
        )(
            delayed(one_dataset)(
                d,
                args.model,
                args.T,
                args.n_abc,
                args.seed,
            )
            for d in range(args.d_obs)
        )
    else:
        results = [
            one_dataset(
                d,
                args.model,
                args.T,
                args.n_abc,
                args.seed,
            )
            for d in range(args.d_obs)
        ]

    results.sort(key=lambda x: x[0])

    theta0 = float(results[0][1])

    proposal_theta = np.stack(
        [r[3] for r in results],
        axis=0,
    )

    oracle = np.asarray(
        [r[2] for r in results],
        dtype=np.float64,
    )

    distance_arrays = {
        method: np.stack(
            [r[4][method] for r in results],
            axis=0,
        )
        for method in METHODS
    }

    # --------------------------------------------------------------
    # Save the raw data FIRST.
    # This is the part that was missing from the historical study.
    # --------------------------------------------------------------
    payload = {
        "proposal_theta": proposal_theta,
        "oracle": oracle,
        "theta0": np.asarray(theta0),
        "methods": np.asarray(METHODS),
        "q_values": np.asarray(Q_VALUES),
        "T": np.asarray(args.T),
        "D_obs": np.asarray(args.d_obs),
        "n_abc": np.asarray(args.n_abc),
        "base_seed": np.asarray(args.seed),
    }

    for method in METHODS:
        payload[f"distance__{method}"] = distance_arrays[method]

    np.savez_compressed(
        out / "raw_common_proposals_and_distances.npz",
        **payload,
    )

    # --------------------------------------------------------------
    # Epsilon / acceptance-fraction sensitivity.
    # --------------------------------------------------------------
    replicate_rows = []

    for q in Q_VALUES:
        for d in range(args.d_obs):
            theta = proposal_theta[d]

            for method in METHODS:
                idx = accepted_indices(
                    distance_arrays[method][d],
                    q,
                )

                post = theta[idx]
                mean = float(np.mean(post))
                lo, hi = np.quantile(post, [0.05, 0.95])

                replicate_rows.append(
                    {
                        "model": args.model,
                        "T": args.T,
                        "dataset": d,
                        "method": method,
                        "q": q,
                        "n_accepted": len(idx),
                        "posterior_mean": mean,
                        "bias": mean - theta0,
                        "sq_error": (mean - theta0) ** 2,
                        "ci_lo": float(lo),
                        "ci_hi": float(hi),
                        "ci_width": float(hi - lo),
                        "covers_truth": int(
                            lo <= theta0 <= hi
                        ),
                    }
                )

    with open(
        out / "epsilon_replicates.csv",
        "w",
        newline="",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=replicate_rows[0].keys(),
        )
        writer.writeheader()
        writer.writerows(replicate_rows)

    summary_rows = []

    for q in Q_VALUES:
        for method in METHODS:
            rows = [
                r
                for r in replicate_rows
                if r["q"] == q
                and r["method"] == method
            ]

            bias = np.asarray(
                [r["bias"] for r in rows]
            )
            sqe = np.asarray(
                [r["sq_error"] for r in rows]
            )
            width = np.asarray(
                [r["ci_width"] for r in rows]
            )
            cover = np.asarray(
                [r["covers_truth"] for r in rows]
            )

            summary_rows.append(
                {
                    "model": args.model,
                    "T": args.T,
                    "method": method,
                    "q": q,
                    "mean_bias": float(np.mean(bias)),
                    "rmse": float(np.sqrt(np.mean(sqe))),
                    "mean_ci_width": float(
                        np.mean(width)
                    ),
                    "coverage": float(
                        np.mean(cover)
                    ),
                    "n_accepted": int(
                        args.n_abc * q
                    ),
                }
            )

    with open(
        out / "epsilon_summary.csv",
        "w",
        newline="",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=summary_rows[0].keys(),
        )
        writer.writeheader()
        writer.writerows(summary_rows)

    # --------------------------------------------------------------
    # Accepted-set overlap at the thesis baseline q = 0.02.
    # --------------------------------------------------------------
    q0 = 0.02

    jaccard = np.eye(len(METHODS), dtype=float)
    raw_pair_rows = []

    for a, b in combinations(range(len(METHODS)), 2):
        method_a = METHODS[a]
        method_b = METHODS[b]

        vals = []

        for d in range(args.d_obs):
            ia = set(
                accepted_indices(
                    distance_arrays[method_a][d],
                    q0,
                ).tolist()
            )
            ib = set(
                accepted_indices(
                    distance_arrays[method_b][d],
                    q0,
                ).tolist()
            )

            intersection = len(ia & ib)
            union = len(ia | ib)
            jac = intersection / union

            vals.append(jac)

            raw_pair_rows.append(
                {
                    "model": args.model,
                    "T": args.T,
                    "dataset": d,
                    "method_a": method_a,
                    "method_b": method_b,
                    "q": q0,
                    "intersection": intersection,
                    "union": union,
                    "jaccard": jac,
                }
            )

        jaccard[a, b] = jaccard[b, a] = np.mean(vals)

    np.savetxt(
        out / "jaccard_q002_matrix.csv",
        jaccard,
        delimiter=",",
        header=",".join(METHODS),
        comments="",
    )

    with open(
        out / "jaccard_q002_replicates.csv",
        "w",
        newline="",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=raw_pair_rows[0].keys(),
        )
        writer.writeheader()
        writer.writerows(raw_pair_rows)

    metadata = {
        "experiment":
            "controlled-epsilon-and-overlap-v1",
        "model": args.model,
        "T": args.T,
        "D_obs": args.d_obs,
        "n_abc": args.n_abc,
        "base_seed": args.seed,
        "q_values": list(Q_VALUES),
        "overlap_q": q0,
        "methods": list(METHODS),
        "truth": theta0,
        "common_proposals":
            True,
        "design_note":
            "Same seed convention and controlled design as "
            "abc_posterior_crossover_v3; raw proposals and "
            "all discrepancy distances retained.",
    }

    with open(out / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print(
        f"COMPLETE: {args.model}, "
        f"T={args.T}, D={args.d_obs}, "
        f"N={args.n_abc}"
    )
    print(
        "Raw proposals/distances + epsilon summaries "
        "+ overlap results saved."
    )


if __name__ == "__main__":
    main()
