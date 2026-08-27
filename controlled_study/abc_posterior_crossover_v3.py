"""
abc_posterior_crossover_v3.py
==============================
Full rejection-ABC posteriors across ALL discrepancies (L0, L1-sq, L1-abs, L2,
L2-energy, auto-dCov, Wasserstein-delay), for experiment 12's actual evaluation
criterion: bias / RMSE / interval width on bilinear + GARCH, compared to the
oracle (conditional MLE).

This is heavier than snr_landscape.py: snr_landscape only scores a fixed theta
grid against simulations (no acceptance/rejection), whereas this script runs a
real rejection-ABC loop (n_abc draws from the prior, simulate, score, keep the
closest accept_frac) per discrepancy, per observed dataset, per T. That is the
actual quantity experiment 12 needs (bias/RMSE/interval width of the ABC
posterior mean/interval), not a proxy.

Designed to be written and validated NOW, before Imperial HPC access arrives,
then submitted as-is (or with n_jobs / T_LIST adjusted to the cluster's core
count and walltime). Auto-dCov is O(T^2) per evaluation, which is exactly why
this is the piece deferred to HPC rather than run locally.

Usage (local validation, small scale):
    python abc_posterior_crossover_v3.py --validate

Usage (full run, e.g. on HPC):
    python abc_posterior_crossover_v3.py --models BILINEAR GARCH \
        --T 250 500 1000 2000 --n-abc 5000 --accept-frac 0.02 \
        --d-obs 30 --n-jobs -1
"""
from __future__ import annotations
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import zlib
import numpy as np

from models import MODELS
from discrepancy_registry import build_registry, rejection_abc_all
from results_io import ResultSaver

try:
    from joblib import Parallel, delayed
    _HAVE_JOBLIB = True
except ImportError:
    _HAVE_JOBLIB = False


# ----------------------------------------------------------------------
# Priors per model (uniform, matching the grid ranges already used in
# snr_landscape / models.py so the ABC prior and the landscape sweep cover
# the same range).
# ----------------------------------------------------------------------
PRIORS = {
    "AR1": dict(lo=-0.20, hi=0.80),
    "BILINEAR": dict(lo=0.00, hi=0.90),
    "GARCH": dict(lo=0.01, hi=0.16),
    "GJR": dict(lo=0.00, hi=0.25),
}


def _draw_prior(model_key, rng):
    p = PRIORS[model_key]
    return rng.uniform(p["lo"], p["hi"])


def _seed_for(base_seed, model_key, T, d):
    mk = zlib.crc32(model_key.encode())
    return np.random.SeedSequence([int(base_seed), int(mk), int(T), int(d)])


# ----------------------------------------------------------------------
# Oracle: conditional-MLE / OLS benchmark, model-specific.
# AR1 -> OLS on phi. BILINEAR -> conditional MLE via recursive residuals
# (already used in bilinear_base.ipynb). GARCH/GJR -> numerical conditional
# MLE via scipy.optimize, since no closed form exists.
# Kept deliberately simple here; if a more refined oracle already exists in
# your bilinear_base.ipynb / AR_control.ipynb, swap it in by replacing the
# body of `oracle_estimate` only -- the rest of this script does not depend
# on the oracle's internals, only on it returning a scalar point estimate.
# ----------------------------------------------------------------------
def oracle_estimate(model_key, x):
    x = np.asarray(x, float)
    if model_key == "AR1":
        xt, xl = x[1:], x[:-1]
        return float(np.sum(xt * xl) / np.sum(xl * xl))
    if model_key == "BILINEAR":
        # Model:
        #   X_t = eps_t + b X_{t-2} eps_{t-1},  eps_t ~ N(0, 1).
        #
        # For a candidate b, invert the recursion exactly:
        #   eps_t(b) = X_t - b X_{t-2} eps_{t-1}(b).
        #
        # The transformation from X_t to eps_t is triangular with unit
        # diagonal Jacobian, so (conditional on the first two observations)
        # the Gaussian conditional MLE minimises sum_t eps_t(b)^2.
        #
        # The recursive objective can occasionally have local minima. A single
        # bounded Brent search is therefore not a reliable "oracle". We first
        # evaluate a dense grid over the prior support, then refine only around
        # the best grid point. This is cheap relative to the ABC simulation.
        from scipy.optimize import minimize_scalar

        lo = float(PRIORS["BILINEAR"]["lo"])
        hi = float(PRIORS["BILINEAR"]["hi"])

        def ssr_scalar(b):
            eps_prev = x[1]
            ssr = 0.0
            for t in range(2, len(x)):
                eps_t = x[t] - b * x[t - 2] * eps_prev
                if not np.isfinite(eps_t) or abs(eps_t) > 1e150:
                    return np.inf
                ssr += eps_t * eps_t
                if not np.isfinite(ssr):
                    return np.inf
                eps_prev = eps_t
            return float(ssr)

        # 181 points gives spacing 0.005 on [0, 0.9].
        grid = np.linspace(lo, hi, 181)
        eps_prev = np.full(grid.shape, x[1], dtype=float)
        ssr_grid = np.zeros_like(grid)
        alive = np.ones_like(grid, dtype=bool)

        with np.errstate(over="ignore", invalid="ignore"):
            for t in range(2, len(x)):
                eps_t = x[t] - grid * x[t - 2] * eps_prev
                bad = (~np.isfinite(eps_t)) | (np.abs(eps_t) > 1e150)
                alive &= ~bad
                eps_t = np.where(alive, eps_t, 0.0)
                ssr_grid = np.where(alive, ssr_grid + eps_t * eps_t, np.inf)
                eps_prev = eps_t

        j = int(np.argmin(ssr_grid))
        left = float(grid[max(0, j - 1)])
        right = float(grid[min(len(grid) - 1, j + 1)])

        if left == right:
            return float(grid[j])

        res = minimize_scalar(
            ssr_scalar,
            bounds=(left, right),
            method="bounded",
            options={"xatol": 1e-9},
        )
        if not res.success or not np.isfinite(res.fun):
            return float(grid[j])

        return float(res.x if res.fun <= ssr_grid[j] else grid[j])
    if model_key in ("GARCH", "GJR"):
        from scipy.optimize import minimize_scalar
        # Numerical conditional MLE is expensive and model-specific; as a
        # placeholder oracle, use a coarse grid + parabolic refinement on the
        # GARCH/GJR log-likelihood recursion directly (no simulation needed).
        def garch_negloglik(theta, x, model_key):
            n = len(x)
            h = np.empty(n)
            h[0] = np.var(x)
            if model_key == "GARCH":
                alpha = theta; beta = 0.85
                omega = max(1e-8, 1.0 - alpha - beta)
                for t in range(1, n):
                    h[t] = max(omega + alpha * x[t - 1] ** 2 + beta * h[t - 1], 1e-10)
            else:  # GJR
                gamma = theta; alpha = 0.05; beta = 0.80
                omega = max(1e-8, 1.0 - alpha - beta - 0.5 * gamma)
                for t in range(1, n):
                    lev = gamma if x[t - 1] < 0.0 else 0.0
                    h[t] = max(omega + (alpha + lev) * x[t - 1] ** 2 + beta * h[t - 1], 1e-10)
            ll = -0.5 * np.sum(np.log(2 * np.pi * h[1:]) + x[1:] ** 2 / h[1:])
            return -ll

        bounds = tuple(PRIORS[model_key].values())
        res = minimize_scalar(garch_negloglik, args=(x, model_key),
                              bounds=bounds, method="bounded")
        if not res.success or not np.isfinite(res.x):
            raise RuntimeError(f"{model_key} oracle optimisation failed: {res.message}")
        return float(res.x)
    raise ValueError(model_key)


# ----------------------------------------------------------------------
# One observed dataset, one T, one model: run rejection ABC for every
# discrepancy, compute bias / RMSE / interval-width / coverage against the
# oracle estimate (used as ground truth proxy) AND against the true theta0
# (used as the ground truth that actually matters for bias/RMSE).
# ----------------------------------------------------------------------
def _posterior_job(d, model_key, T, n_abc, accept_frac, base_seed,
                   include_exact_wasserstein, include_l2_energy, ci_level):
    m = MODELS[model_key]
    sim = m["simulate"]; theta0 = m["theta0"]
    rng = np.random.default_rng(_seed_for(base_seed, model_key, T, d))

    x_obs = sim(theta0, T, rng)
    oracle = oracle_estimate(model_key, x_obs)

    reg = build_registry(include_exact_wasserstein, include_l2_energy)
    out = rejection_abc_all(
        x_obs,
        simulate=lambda th, r: sim(th, T, r),
        draw_prior=lambda r: _draw_prior(model_key, r),
        rng=rng, n_abc=n_abc, accept_frac=accept_frac, registry=reg,
    )

    lo_q, hi_q = (1 - ci_level) / 2, 1 - (1 - ci_level) / 2
    rows = {}
    for k, v in out.items():
        post = np.asarray(v["theta"], dtype=float)
        if post.size == 0 or not np.all(np.isfinite(post)):
            raise RuntimeError(
                f"Invalid posterior sample for {model_key}, T={T}, dataset={d}, "
                f"discrepancy={k}: size={post.size}"
            )
        post_mean = float(np.mean(post))
        ci_lo, ci_hi = np.quantile(post, [lo_q, hi_q])
        bias_truth = post_mean - theta0
        bias_oracle = post_mean - oracle
        rows[k] = dict(
            label=v["label"],
            post_mean=post_mean,
            bias_vs_truth=bias_truth,
            sq_err_vs_truth=bias_truth ** 2,
            bias_vs_oracle=bias_oracle,
            sq_err_vs_oracle=bias_oracle ** 2,
            ci_lo=float(ci_lo),
            ci_hi=float(ci_hi),
            ci_width=float(ci_hi - ci_lo),
            covers_truth=bool(ci_lo <= theta0 <= ci_hi),
            covers_oracle=bool(ci_lo <= oracle <= ci_hi),
            n_accepted=int(post.size),
        )
    return d, theta0, oracle, rows


def run_posterior_crossover(model_key, T, D_obs=30, n_abc=5000, accept_frac=0.02,
                            seed=20260616, n_jobs=-1,
                            include_exact_wasserstein=False, include_l2_energy=True,
                            ci_level=0.90, verbose=True):
    """Run independent observed-dataset replicates and aggregate posterior metrics.

    The returned object preserves all replicate-level quantities needed for the
    final analysis: posterior means, interval endpoints, errors relative to the
    true parameter and conditional-MLE oracle, and coverage of both targets.
    """
    if D_obs < 1:
        raise ValueError("D_obs must be at least 1")
    if n_abc < 1:
        raise ValueError("n_abc must be at least 1")
    if not 0.0 < accept_frac < 1.0:
        raise ValueError("accept_frac must lie strictly between 0 and 1")
    if not 0.0 < ci_level < 1.0:
        raise ValueError("ci_level must lie strictly between 0 and 1")

    args = (model_key, T, n_abc, accept_frac, seed,
            include_exact_wasserstein, include_l2_energy, ci_level)
    if _HAVE_JOBLIB and n_jobs != 1:
        results = Parallel(n_jobs=n_jobs, backend="loky", verbose=5 if verbose else 0)(
            delayed(_posterior_job)(d, *args) for d in range(D_obs))
    else:
        results = [_posterior_job(d, *args) for d in range(D_obs)]
    results.sort(key=lambda t: t[0])

    keys = list(results[0][3].keys())
    theta0 = float(results[0][1])
    oracle = np.asarray([r[2] for r in results], dtype=float)
    if not np.all(np.isfinite(oracle)):
        raise RuntimeError(f"Non-finite oracle estimate found for {model_key}, T={T}")

    oracle_error = oracle - theta0
    out = {
        "model": model_key,
        "T": T,
        "D_obs": D_obs,
        "n_abc": n_abc,
        "accept_frac": accept_frac,
        "ci_level": ci_level,
        "theta0": theta0,
        "oracle": oracle,
        "oracle_mean": float(oracle.mean()),
        "oracle_mean_bias_vs_truth": float(oracle_error.mean()),
        "oracle_rmse_vs_truth": float(np.sqrt(np.mean(oracle_error ** 2))),
        "curves": {},
    }

    for k in keys:
        post_mean = np.asarray([r[3][k]["post_mean"] for r in results], dtype=float)
        bias_truth = np.asarray([r[3][k]["bias_vs_truth"] for r in results], dtype=float)
        sq_err_truth = np.asarray([r[3][k]["sq_err_vs_truth"] for r in results], dtype=float)
        bias_oracle = np.asarray([r[3][k]["bias_vs_oracle"] for r in results], dtype=float)
        sq_err_oracle = np.asarray([r[3][k]["sq_err_vs_oracle"] for r in results], dtype=float)
        ci_lo = np.asarray([r[3][k]["ci_lo"] for r in results], dtype=float)
        ci_hi = np.asarray([r[3][k]["ci_hi"] for r in results], dtype=float)
        ci_width = np.asarray([r[3][k]["ci_width"] for r in results], dtype=float)
        covers_truth = np.asarray([r[3][k]["covers_truth"] for r in results], dtype=bool)
        covers_oracle = np.asarray([r[3][k]["covers_oracle"] for r in results], dtype=bool)
        n_accepted = np.asarray([r[3][k]["n_accepted"] for r in results], dtype=int)

        out["curves"][k] = {
            "label": results[0][3][k]["label"],
            "post_mean": post_mean,
            "bias_vs_truth": bias_truth,
            "mean_bias_vs_truth": float(bias_truth.mean()),
            "rmse_vs_truth": float(np.sqrt(sq_err_truth.mean())),
            "bias_vs_oracle": bias_oracle,
            "mean_bias_vs_oracle": float(bias_oracle.mean()),
            "rmse_vs_oracle": float(np.sqrt(sq_err_oracle.mean())),
            "ci_lo": ci_lo,
            "ci_hi": ci_hi,
            "ci_width": ci_width,
            "mean_ci_width": float(ci_width.mean()),
            "covers_truth": covers_truth,
            "coverage_truth": float(covers_truth.mean()),
            "covers_oracle": covers_oracle,
            "coverage_oracle": float(covers_oracle.mean()),
            "n_accepted": n_accepted,
            # Backward-compatible aliases used by any existing plotting code.
            "bias": bias_truth,
            "mean_bias": float(bias_truth.mean()),
            "rmse": float(np.sqrt(sq_err_truth.mean())),
            "coverage": float(covers_truth.mean()),
        }
    return out


def summarise(results):
    print(f"\n=== {results['model']} T={results['T']} "
          f"(D={results['D_obs']}, n_abc={results['n_abc']}, "
          f"accept={results['accept_frac']}) ===")
    print(
        f"oracle: mean={results['oracle_mean']:.4f}, "
        f"bias_vs_truth={results['oracle_mean_bias_vs_truth']:.4f}, "
        f"rmse_vs_truth={results['oracle_rmse_vs_truth']:.4f}"
    )
    print(
        f"{'disc':12s} {'bias_T':>9s} {'rmse_T':>9s} "
        f"{'bias_O':>9s} {'rmse_O':>9s} {'width':>9s} "
        f"{'cov_T':>7s} {'cov_O':>7s} {'nacc':>6s}"
    )
    for k, c in results["curves"].items():
        nacc = int(np.min(c["n_accepted"]))
        print(
            f"{k:12s} {c['mean_bias_vs_truth']:9.4f} "
            f"{c['rmse_vs_truth']:9.4f} {c['mean_bias_vs_oracle']:9.4f} "
            f"{c['rmse_vs_oracle']:9.4f} {c['mean_ci_width']:9.4f} "
            f"{c['coverage_truth']:7.3f} {c['coverage_oracle']:7.3f} "
            f"{nacc:6d}"
        )


def _read_index_raw(result_dir):
    """Read results_index.jsonl as raw nested dicts (NOT via load_index/pandas).
    pd.json_normalize flattens nested 'params'/'meta' dicts into dotted column
    names (e.g. 'params.T'), which silently breaks any code that does
    row.get('params') expecting a dict -- it returns None instead, so a guard
    written against load_index's output never matches. Read the JSONL directly
    to keep 'params' as a real nested dict."""
    import json
    from pathlib import Path
    p = Path(result_dir) / "results_index.jsonl"
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]


def already_saved(saver, model_key, T, D_obs, n_abc, accept_frac, ci_level):
    """Skip-existing guard. Reads the raw JSONL index (see _read_index_raw) so
    nested 'params' survives intact."""
    rows = _read_index_raw(saver.result_dir)
    for row in rows:
        if row.get("experiment") != saver.experiment:
            continue
        if row.get("model") != model_key:
            continue
        p = row.get("params", {}) or {}
        if (p.get("T") == T and p.get("D") == D_obs
                and p.get("nabc") == n_abc and p.get("accept") == accept_frac
                and p.get("ci") == ci_level and p.get("schema") == 3):
            return True
    return False


def run_and_save(model_keys, T_list, saver, D_obs=30, n_abc=5000,
                 accept_frac=0.02, n_jobs=-1, seed=20260616,
                 include_exact_wasserstein=False, include_l2_energy=True,
                 ci_level=0.90):
    all_results = []
    for T in T_list:
        for mk in model_keys:
            if already_saved(saver, mk, T, D_obs, n_abc, accept_frac, ci_level):
                print(f"[skip] {mk} T={T} posterior crossover already saved")
                continue
            res = run_posterior_crossover(
                mk, T, D_obs=D_obs, n_abc=n_abc, accept_frac=accept_frac,
                seed=seed, n_jobs=n_jobs,
                include_exact_wasserstein=include_exact_wasserstein,
                include_l2_energy=include_l2_energy, ci_level=ci_level)
            summarise(res)
            all_results.append(res)

            payload = {
                "oracle": res["oracle"],
                **{f"{k}__post_mean": c["post_mean"] for k, c in res["curves"].items()},
                **{f"{k}__bias_vs_truth": c["bias_vs_truth"] for k, c in res["curves"].items()},
                **{f"{k}__bias_vs_oracle": c["bias_vs_oracle"] for k, c in res["curves"].items()},
                **{f"{k}__ci_lo": c["ci_lo"] for k, c in res["curves"].items()},
                **{f"{k}__ci_hi": c["ci_hi"] for k, c in res["curves"].items()},
                **{f"{k}__ci_width": c["ci_width"] for k, c in res["curves"].items()},
                **{f"{k}__covers_truth": c["covers_truth"].astype(np.int8)
                   for k, c in res["curves"].items()},
                **{f"{k}__covers_oracle": c["covers_oracle"].astype(np.int8)
                   for k, c in res["curves"].items()},
                **{f"{k}__n_accepted": c["n_accepted"] for k, c in res["curves"].items()},
            }
            saver.save(
                payload,
                model=mk,
                params={
                    "theta0": res["theta0"], "T": T, "D": D_obs,
                    "nabc": n_abc, "accept": accept_frac,
                    "ci": ci_level, "disc": "ALL", "schema": 3,
                },
                meta={
                    "experiment_kind": "abc_posterior_crossover_v3",
                    "oracle_summary": {
                        "method": (
                            "global_grid_plus_local_conditional_MLE"
                            if mk == "BILINEAR"
                            else "conditional_Gaussian_MLE"
                        ),
                        "mean": res["oracle_mean"],
                        "mean_bias_vs_truth": res["oracle_mean_bias_vs_truth"],
                        "rmse_vs_truth": res["oracle_rmse_vs_truth"],
                    },
                    "scalar_summary": {
                        k: {
                            "mean_bias_vs_truth": c["mean_bias_vs_truth"],
                            "rmse_vs_truth": c["rmse_vs_truth"],
                            "mean_bias_vs_oracle": c["mean_bias_vs_oracle"],
                            "rmse_vs_oracle": c["rmse_vs_oracle"],
                            "mean_ci_width": c["mean_ci_width"],
                            "coverage_truth": c["coverage_truth"],
                            "coverage_oracle": c["coverage_oracle"],
                            "n_accepted_min": int(np.min(c["n_accepted"])),
                        }
                        for k, c in res["curves"].items()
                    },
                },
            )
    return all_results


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", nargs="+", default=["BILINEAR", "GARCH"],
                    choices=list(MODELS.keys()))
    ap.add_argument("--T", nargs="+", type=int, default=[250, 500, 1000, 2000])
    ap.add_argument("--n-abc", type=int, default=5000)
    ap.add_argument("--accept-frac", type=float, default=0.02)
    ap.add_argument("--d-obs", type=int, default=30)
    ap.add_argument("--n-jobs", type=int, default=-1)
    ap.add_argument("--seed", type=int, default=20260616)
    ap.add_argument("--result-dir", default="posterior_results_v3")
    ap.add_argument("--ci-level", type=float, default=0.90)
    ap.add_argument("--validate", action="store_true",
                    help="Tiny local smoke test (D=3, n_abc=200, T=[100]) "
                         "to confirm correctness before submitting to HPC.")
    args = ap.parse_args()

    saver = ResultSaver("abc-posterior-crossover-v3", result_dir=args.result_dir,
                        base_meta={"seed": args.seed})

    if args.validate:
        print(">>> VALIDATION RUN (tiny scale, local) <<<")
        run_and_save(["BILINEAR", "GARCH"], [100], saver,
                     D_obs=3, n_abc=200, accept_frac=0.05,
                     n_jobs=1, seed=args.seed)
        print(">>> validation complete: this is only a correctness check. "
              "Confirm the BILINEAR oracle is now near b=0.5 (with D=3 it need "
              "not be exact), and that the output contains 'oracle', "
              "'*__bias_vs_oracle', '*__ci_lo', and '*__ci_hi' arrays. "
              "Do not interpret D=3 discrepancy results. <<<")
        return

    run_and_save(args.models, args.T, saver,
                 D_obs=args.d_obs, n_abc=args.n_abc,
                 accept_frac=args.accept_frac, n_jobs=args.n_jobs,
                 seed=args.seed, ci_level=args.ci_level)


if __name__ == "__main__":
    main()