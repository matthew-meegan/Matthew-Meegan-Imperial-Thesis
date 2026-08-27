from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from abc_posterior_crossover_v3 import (
    PRIORS,
    _seed_for,
    oracle_estimate,
)
from discrepancy_registry import build_registry
from models import MODELS


MODEL = "GJR"
METHODS = ("L2", "L2-energy")


def posterior_summary(theta, distance, n_keep, truth):
    idx = np.argpartition(distance, n_keep - 1)[:n_keep]
    idx = idx[np.argsort(distance[idx])]

    post = theta[idx]
    lo, hi = np.quantile(post, [0.05, 0.95])
    mean = float(np.mean(post))

    return {
        "idx": idx,
        "post": post,
        "mean": mean,
        "bias": mean - truth,
        "sq_error": (mean - truth) ** 2,
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "ci_width": float(hi - lo),
        "covers_truth": bool(lo <= truth <= hi),
        "epsilon": float(distance[idx[-1]]),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=int, required=True)
    ap.add_argument("--T", type=int, default=2000)
    ap.add_argument("--n-abc", type=int, default=10000)
    ap.add_argument("--accept-frac", type=float, default=0.02)
    ap.add_argument("--seed", type=int, default=20260616)
    ap.add_argument("--output-root", required=True)
    args = ap.parse_args()

    d = args.dataset

    model = MODELS[MODEL]
    simulate = model["simulate"]
    truth = float(model["theta0"])
    prior = PRIORS[MODEL]

    # Exact seed convention used by the original controlled study.
    rng = np.random.default_rng(
        _seed_for(args.seed, MODEL, args.T, d)
    )

    # Observed series generated first, then the common proposal stream.
    x_obs = simulate(truth, args.T, rng)
    oracle = float(oracle_estimate(MODEL, x_obs))

    registry = build_registry(
        include_exact_wasserstein=False,
        include_l2_energy=True,
    )

    entries = {m: registry[m] for m in METHODS}
    preps = {
        m: entries[m]["prepare"](x_obs)
        for m in METHODS
    }

    theta = np.empty(args.n_abc, dtype=np.float64)
    distances = {
        m: np.empty(args.n_abc, dtype=np.float64)
        for m in METHODS
    }

    start = time.perf_counter()

    # Crucially, every simulated series is scored by BOTH methods.
    for i in range(args.n_abc):
        th = float(rng.uniform(prior["lo"], prior["hi"]))
        xs = simulate(th, args.T, rng)

        theta[i] = th

        for m in METHODS:
            distances[m][i] = entries[m]["distance"](
                preps[m],
                xs,
            )

    elapsed = time.perf_counter() - start

    n_keep = max(1, int(args.n_abc * args.accept_frac))

    summaries = {
        m: posterior_summary(
            theta,
            distances[m],
            n_keep,
            truth,
        )
        for m in METHODS
    }

    idx_l2 = set(summaries["L2"]["idx"].tolist())
    idx_int = set(
        summaries["L2-energy"]["idx"].tolist()
    )

    intersection = len(idx_l2 & idx_int)
    union = len(idx_l2 | idx_int)
    jaccard = intersection / union

    rho, rho_p = spearmanr(
        distances["L2"],
        distances["L2-energy"],
    )

    out = (
        Path(args.output_root)
        / f"dataset_{d:03d}"
    )
    out.mkdir(parents=True, exist_ok=True)

    # Keep all proposals/distances so no rerun is needed later.
    np.savez_compressed(
        out / "focused_l2_integrated_result.npz",

        proposal_theta=theta,

        distance_L2=distances["L2"],
        distance_L2_energy=distances["L2-energy"],

        accepted_idx_L2=summaries["L2"]["idx"],
        accepted_idx_L2_energy=
            summaries["L2-energy"]["idx"],

        accepted_theta_L2=summaries["L2"]["post"],
        accepted_theta_L2_energy=
            summaries["L2-energy"]["post"],

        truth=np.asarray(truth),
        oracle=np.asarray(oracle),

        jaccard=np.asarray(jaccard),
        spearman_rho=np.asarray(rho),
        spearman_p=np.asarray(rho_p),

        T=np.asarray(args.T),
        n_abc=np.asarray(args.n_abc),
        accept_frac=np.asarray(args.accept_frac),
        base_seed=np.asarray(args.seed),
    )

    metadata = {
        "experiment":
            "focused-full-L2-vs-integrated-ECF-GJR-v1",
        "model": MODEL,
        "parameter": model["param"],
        "truth": truth,
        "prior": {
            "lo": prior["lo"],
            "hi": prior["hi"],
        },
        "dataset": d,
        "T": args.T,
        "n_abc": args.n_abc,
        "accept_frac": args.accept_frac,
        "n_accepted": n_keep,
        "base_seed": args.seed,
        "oracle": oracle,
        "elapsed_seconds": elapsed,

        "L2": {
            k: v
            for k, v in summaries["L2"].items()
            if k not in ("idx", "post")
        },

        "Integrated_ECF_profile": {
            k: v
            for k, v in summaries["L2-energy"].items()
            if k not in ("idx", "post")
        },

        "accepted_set_intersection": intersection,
        "accepted_set_union": union,
        "accepted_set_jaccard": jaccard,

        "distance_spearman_rho": float(rho),
        "distance_spearman_p": float(rho_p),

        "design_note":
            "Full Level 2 and the Integrated ECF profile score "
            "the identical 10000 simulated proposal series. "
            "The Integrated ECF profile collapses each lag's "
            "Gaussian-weighted ECF dependence surface to scalar "
            "energy before comparing observed and simulated data.",
    }

    with (out / "metadata.json").open("w") as f:
        json.dump(metadata, f, indent=2)

    print("==========================================")
    print("L2 VS INTEGRATED ECF COMPLETE")
    print(f"dataset:           {d}")
    print(f"truth gamma:       {truth:.6f}")
    print(f"oracle gamma:      {oracle:.6f}")
    print(f"L2 mean:           {summaries['L2']['mean']:.6f}")
    print(
        f"Integrated mean:   "
        f"{summaries['L2-energy']['mean']:.6f}"
    )
    print(f"Jaccard:           {jaccard:.6f}")
    print(f"distance Spearman: {rho:.6f}")
    print(f"elapsed seconds:   {elapsed:.2f}")
    print("==========================================")


if __name__ == "__main__":
    main()
